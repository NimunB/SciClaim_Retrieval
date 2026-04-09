"""Utilities for dual-query reformulation used by rewriting pipelines.

This module mirrors the notebook logic:
- Generate two rewritten queries from one claim with a single LLM call.
- Keep one query BM25-friendly (keyword-focused) and one dense-friendly
  (natural-language, semantically faithful).
- Apply lightweight per-retriever normalization before retrieval.
"""

import json
import importlib.util
import os
import re
import sys
from typing import Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_device

REWRITE_MODEL_NAME = os.getenv("REWRITE_MODEL_NAME", "Qwen/Qwen3-1.7B")


def build_rewrite_messages(claim: str) -> List[Dict[str, str]]:
	"""Create the single user message used for dual-branch query rewriting.

	The prompt requests strict JSON with exactly two keys:
	- sparse_query: optimized for BM25 lexical matching.
	- dense_query: optimized for dense semantic retrieval.
	"""
	user_prompt = f"""
You are assisting a scientific information retrieval pipeline.

Your task is to rewrite the following scientific claim into TWO different retrieval-oriented queries.

Return exactly two fields in valid JSON:

1) sparse_query
Purpose:
- optimized for BM25 / sparse lexical retrieval

Requirements:
- short
- keyword-focused
- preserve the most important biomedical / scientific entities
- preserve core relations and discriminative terms
- remove filler words and unnecessary phrasing
- do not turn it into a question unless needed
- do not add new terminology not supported by the claim

2) dense_query
Purpose:
- optimized for dense semantic retrieval

Requirements:
- one complete natural sentence
- semantically clear and faithful to the claim
- preserve the scientific meaning exactly
- preserve negation, comparison, uncertainty, and causality if present
- do not add new facts, explanations, or background knowledge

Global rules:
- keep the original meaning unchanged
- do not hallucinate
- do not explain your answer
- do not output markdown
- return ONLY valid JSON

Output format:
{{
  "sparse_query": "...",
  "dense_query": "..."
}}

Claim:
{claim} /no_think
""".strip()

	return [{"role": "user", "content": user_prompt}]


def load_rewrite_model(
	model_name: str = REWRITE_MODEL_NAME,
	torch_dtype: Optional[torch.dtype] = None,
):
	"""Load tokenizer and model for rewriting.

	Notes:
	- Uses `device_map="auto"` for pragmatic placement.
	- Defaults to fp16 on CUDA and fp32 otherwise.
	- If `HF_TOKEN` is set, `transformers` will use it automatically.
	"""
	device = get_device()
	# Causal LMs (e.g. Qwen3) segfault on MPS; fall back to CPU for the LLM only.
	# Sentence-transformer models (dense retrieval, reranking) still use MPS.
	llm_device = device if device == "cuda" else "cpu"
	if torch_dtype is None:
		torch_dtype = torch.float16 if llm_device == "cuda" else torch.float32

	tokenizer = AutoTokenizer.from_pretrained(model_name)
	has_accelerate = importlib.util.find_spec("accelerate") is not None
	model_kwargs = {"torch_dtype": torch_dtype}
	if has_accelerate and llm_device == "cuda":
		model_kwargs["device_map"] = "auto"

	model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

	if not (has_accelerate and llm_device == "cuda"):
		model = model.to(llm_device)

	# Some tokenizers do not define a pad token; generation needs one.
	if tokenizer.pad_token is None:
		tokenizer.pad_token = tokenizer.eos_token

	return tokenizer, model


def extract_json_multi_block(text: str) -> Dict[str, str]:
	"""Extract JSON objects from model text and merge them.

	Why this exists:
	LLM outputs can include extra prose or multiple JSON snippets. We recover
	structured fields robustly by scanning for JSON-like blocks.
	"""
	result: Dict[str, str] = {}
	matches = re.findall(r"\{.*?\}", text, flags=re.DOTALL)

	for block in matches:
		try:
			parsed = json.loads(block)
			if isinstance(parsed, dict):
				result.update(parsed)
			continue
		except json.JSONDecodeError:
			pass

		# Best-effort fallback for single-quoted JSON-ish output.
		try:
			parsed = json.loads(block.replace("'", '"'))
			if isinstance(parsed, dict):
				result.update(parsed)
		except Exception:
			continue

	if not result:
		# Fallback for outputs that are not strict JSON but still include fields.
		sparse_match = re.search(
			r'"?sparse_query"?\s*:\s*"([^"\n]+)"', text, flags=re.IGNORECASE
		)
		dense_match = re.search(
			r'"?dense_query"?\s*:\s*"([^"\n]+)"', text, flags=re.IGNORECASE
		)
		if sparse_match and dense_match:
			return {
				"sparse_query": sparse_match.group(1).strip(),
				"dense_query": dense_match.group(1).strip(),
			}

		raise ValueError(f"Could not parse any JSON from output:\n{text[:300]}...")

	return result


@torch.no_grad()
def rewrite_query_dual(
	claim: str,
	tokenizer,
	model,
	max_new_tokens: int = 180,
) -> Dict[str, str]:
	"""Generate dual rewritten queries with one LLM call.

	Returns a dict with:
	- claim
	- sparse_query
	- dense_query
	- raw_output
	"""
	messages = build_rewrite_messages(claim)

	# Qwen3 can emit reasoning traces by default. Disable thinking when supported.
	try:
		prompt = tokenizer.apply_chat_template(
			messages,
			tokenize=False,
			add_generation_prompt=True,
			enable_thinking=False,
		)
	except TypeError:
		prompt = tokenizer.apply_chat_template(
			messages,
			tokenize=False,
			add_generation_prompt=True,
		)

	inputs = tokenizer(
		prompt,
		return_tensors="pt",
		truncation=True,
		max_length=2048,
	).to(model.device)

	outputs = model.generate(
		**inputs,
		max_new_tokens=max_new_tokens,
		pad_token_id=tokenizer.pad_token_id,
		eos_token_id=tokenizer.eos_token_id,
		do_sample=False,
	)

	generated = tokenizer.decode(
		outputs[0][inputs["input_ids"].shape[1]:],
		skip_special_tokens=True,
	)

	# Remove thought blocks before parsing structured output. The block may be
	# unclosed if max_new_tokens was hit before </think> was emitted.
	clean_generated = re.sub(r"<think>.*?(?:</think>|$)", "", generated, flags=re.DOTALL).strip()
	text_to_parse = clean_generated or generated

	parsed = extract_json_multi_block(text_to_parse)

	return {
		"claim": claim,
		"sparse_query": str(parsed.get("sparse_query", "")).strip(),
		"dense_query": str(parsed.get("dense_query", "")).strip(),
		"raw_output": generated,
	}


def normalize_bm25_query(text: str) -> str:
	"""Normalize sparse query text for BM25.

	Why a dedicated normalizer:
	BM25 is lexical. Lowercasing and whitespace normalization reduce pointless
	token variation and make keyword matching more stable.
	"""
	text = text.lower()
	text = re.sub(r"\s+", " ", text).strip()
	return text


def normalize_dense_query(text: str) -> str:
	"""Normalize dense query text for embedding retrieval.

	Why separate from BM25 normalization:
	Dense retrievers are semantic and generally less case-sensitive, so we only
	remove control characters and normalize whitespace, preserving wording.
	"""
	text = re.sub(r"[\x00-\x1f\x7f]", " ", text)
	text = re.sub(r"\s+", " ", text).strip()
	return text


def rewrite_and_normalize_claim(
	claim: str,
	tokenizer,
	model,
	max_new_tokens: int = 180,
	fallback_to_original: bool = True,
) -> Dict[str, str]:
	"""Convenience wrapper used by pipelines.

	Runs dual rewriting and returns both raw and normalized query variants.
	"""
	try:
		rewritten = rewrite_query_dual(
			claim=claim,
			tokenizer=tokenizer,
			model=model,
			max_new_tokens=max_new_tokens,
		)
		rewrite_status = "success"
	except Exception as exc:
		if not fallback_to_original:
			raise

		# Fail-open behavior: keep pipeline running using the original claim.
		rewritten = {
			"claim": claim,
			"sparse_query": claim,
			"dense_query": claim,
			"raw_output": f"[rewrite-fallback] {type(exc).__name__}: {exc}",
		}
		rewrite_status = "fallback"

	sparse_query = normalize_bm25_query(rewritten["sparse_query"])
	dense_query = normalize_dense_query(rewritten["dense_query"])

	return {
		"claim": claim,
		"sparse_query": sparse_query,
		"dense_query": dense_query,
		"raw_rewrite_output": rewritten["raw_output"],
		"rewrite_status": rewrite_status,
	}


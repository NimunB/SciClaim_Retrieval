"""Generation module for scientific claim verification.

Given a claim and a list of retrieved evidence documents, an LLM produces:
  - Verdict: SUPPORTS / REFUTES / NOT_ENOUGH_INFO
  - Evidence summary, reasoning, counter evidence

The prompt mirrors the notebook (April_8.ipynb, Cell 97).
"""

import importlib.util
import json
import os
import re
import sys
from typing import Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_device

# Default to a Qwen instruct model for generation.
# Llama alternative: "meta-llama/Llama-3.2-3B-Instruct"
DEFAULT_GENERATOR_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
GENERATOR_MODEL_NAME = os.getenv("GENERATOR_MODEL_NAME", DEFAULT_GENERATOR_MODEL_NAME)


def load_generator_model(
    model_name: str = GENERATOR_MODEL_NAME,
    torch_dtype: Optional[torch.dtype] = None,
):
    """Load tokenizer and model for verdict generation.

    Device preference order for causal LLMs:
    1) CUDA (if available)
    2) MPS (if available)
    3) CPU
    """
    device = get_device()
    llm_device = device if device in {"cuda", "mps"} else "cpu"
    if torch_dtype is None:
        torch_dtype = torch.float16 if llm_device in {"cuda", "mps"} else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    has_accelerate = importlib.util.find_spec("accelerate") is not None
    model_kwargs = {"torch_dtype": torch_dtype}
    if has_accelerate and llm_device == "cuda":
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    if not (has_accelerate and llm_device == "cuda"):
        model = model.to(llm_device)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer, model


def build_generation_messages(claim: str, top_docs: List[Dict]) -> List[Dict[str, str]]:
    """Build the fact-checking prompt from the notebook (April_8.ipynb, Cell 97).

    Args:
        claim: The scientific claim to verify.
        top_docs: List of dicts with at least a "text" key (and optionally "doc_id").
                  Typically the top-3 reranked documents.
    """
    evidence_lines = "\n".join(
        f"[{i + 1}] {doc['text']}" for i, doc in enumerate(top_docs)
    )

    user_content = f"""Claim: {claim}
Evidence:
{evidence_lines}

Tasks:
1. Summarize each evidence in 1 sentence
2. Decide: SUPPORTS / REFUTES / NOT ENOUGH INFO
3. Explain reasoning using evidence
4. If REFUTES, identify contradictory evidence

Rules:
- Use ONLY provided evidence
- Do NOT use outside knowledge
- Cite [1], [2], etc.
- Be concise and factual

Output format (STRICTLY):
Verdict: SUPPORTS / REFUTES / NOT ENOUGH INFO
Evidence Summary:
[1] ...
[2] ...
[3] ...
Reasoning:
...
Counter Evidence:
(if REFUTES, else write "None")"""

    return [
        {"role": "system", "content": "You are a scientific fact-checking system."},
        {"role": "user", "content": user_content},
    ]


def extract_verdict(raw_output: str) -> str:
    """Extract structured verdict from raw LLM output.

    Returns one of: SUPPORTS, REFUTES, NOT_ENOUGH_INFO, UNKNOWN.
    """
    match = re.search(
        r"Verdict:\s*(SUPPORTS|REFUTES|NOT ENOUGH INFO)",
        raw_output,
        flags=re.IGNORECASE,
    )
    if not match:
        return "UNKNOWN"
    verdict = match.group(1).strip().upper()
    if verdict == "NOT ENOUGH INFO":
        return "NOT_ENOUGH_INFO"
    return verdict


def _extract_section(raw_output: str, section: str) -> str:
    """Extract a named section from structured LLM output."""
    pattern = rf"{re.escape(section)}:\s*(.*?)(?=\n[A-Z][^\n]*:|$)"
    match = re.search(pattern, raw_output, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""


@torch.no_grad()
def generate_verdict(
    claim: str,
    top_docs: List[Dict],
    tokenizer,
    model,
    max_new_tokens: int = 512,
) -> Dict[str, str]:
    """Run the fact-checking LLM and return a structured result dict.

    Args:
        claim: The scientific claim.
        top_docs: Top-k retrieved/reranked docs (each with "text" key).
        tokenizer: Loaded tokenizer.
        model: Loaded causal LM.
        max_new_tokens: Max tokens to generate.

    Returns:
        Dict with keys: verdict, evidence_summary, reasoning, counter_evidence, raw_output.
    """
    messages = build_generation_messages(claim, top_docs)

    try:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        # Fallback for tokenizers that don't support chat templates
        system = messages[0]["content"]
        user = messages[1]["content"]
        prompt = f"<s>[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{user} [/INST]"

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

    raw_output = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )

    verdict = extract_verdict(raw_output)
    evidence_summary = _extract_section(raw_output, "Evidence Summary")
    reasoning = _extract_section(raw_output, "Reasoning")
    counter_evidence = _extract_section(raw_output, "Counter Evidence")

    return {
        "verdict": verdict,
        "evidence_summary": evidence_summary,
        "reasoning": reasoning,
        "counter_evidence": counter_evidence,
        "raw_output": raw_output,
    }


def load_gold_verdicts(queries_path: str) -> Dict[str, str]:
    """Load gold verdict labels from SciFact queries.jsonl metadata.

    The BEIR SciFact download embeds evidence labels in the metadata field:
    - metadata == {}                                  -> NOT_ENOUGH_INFO
    - count(CONTRADICT) >= count(SUPPORT), with any evidence -> REFUTES
    - count(SUPPORT) > count(CONTRADICT)              -> SUPPORTS
    - neither label present                            -> NOT_ENOUGH_INFO

    Args:
        queries_path: Path to data/scifact/queries.jsonl.

    Returns:
        Dict mapping query_id (str) to verdict label (str).
    """
    gold: Dict[str, str] = {}
    with open(queries_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            query_id = str(row["_id"])
            metadata = row.get("metadata", {})

            if not metadata:
                gold[query_id] = "NOT_ENOUGH_INFO"
                continue

            support_count = 0
            contradict_count = 0
            for evidence_list in metadata.values():
                for ev in evidence_list:
                    label = ev.get("label", "").upper()
                    if label == "SUPPORT":
                        support_count += 1
                    elif label == "CONTRADICT":
                        contradict_count += 1

            if contradict_count >= support_count and (contradict_count + support_count) > 0:
                gold[query_id] = "REFUTES"
            elif support_count > contradict_count:
                gold[query_id] = "SUPPORTS"
            else:
                gold[query_id] = "NOT_ENOUGH_INFO"

    return gold

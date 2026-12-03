import json
import re

from sciclaim.config import REWRITE_MODEL_NAME
from sciclaim.data import normalize_bm25_query, normalize_dense_query
from sciclaim.llm import chat, load_causal_lm

# One prompt asks for two rewrites: keywords for BM25 and a clean sentence for dense search
REWRITE_PROMPT = """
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


# Build the single user message sent to the rewriting model
def build_rewrite_messages(claim: str) -> list:
    return [{"role": "user", "content": REWRITE_PROMPT.format(claim=claim)}]


# Load the rewriting model; it stays on CPU on Macs because Qwen3 crashes on the Apple GPU
def load_rewrite_model(model_name: str = REWRITE_MODEL_NAME):
    return load_causal_lm(model_name, allow_mps=False)


# Pull the two query fields out of model text that may include extra prose
def extract_json_multi_block(text: str) -> dict:
    result = {}
    # Try every {...} block, since models sometimes emit more than one
    for block in re.findall(r"\{.*?\}", text, flags=re.DOTALL):
        for candidate in (block, block.replace("'", '"')):
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                result.update(parsed)
            break
    if result:
        return result
    # Last resort: find the two fields by name even if the JSON is malformed
    sparse = re.search(r'"?sparse_query"?\s*:\s*"([^"\n]+)"', text, flags=re.IGNORECASE)
    dense = re.search(r'"?dense_query"?\s*:\s*"([^"\n]+)"', text, flags=re.IGNORECASE)
    if sparse and dense:
        return {"sparse_query": sparse.group(1).strip(), "dense_query": dense.group(1).strip()}
    raise ValueError(f"Could not parse any JSON from output: {text[:300]}")


# Ask the model for both rewrites in one call
def rewrite_query_dual(claim: str, tokenizer, model, max_new_tokens: int = 180) -> dict:
    generated = chat(tokenizer, model, build_rewrite_messages(claim), max_new_tokens, enable_thinking=False)
    # Strip any reasoning block, which may be unclosed if the token limit was hit
    cleaned = re.sub(r"<think>.*?(?:</think>|$)", "", generated, flags=re.DOTALL).strip()
    parsed = extract_json_multi_block(cleaned or generated)
    sparse_query = str(parsed.get("sparse_query", "")).strip()
    dense_query = str(parsed.get("dense_query", "")).strip()
    # An empty rewrite is as useless as an unparseable one
    if not sparse_query or not dense_query:
        raise ValueError("Rewrite is missing sparse_query or dense_query")
    return {"sparse_query": sparse_query, "dense_query": dense_query, "raw_output": generated}


# Rewrite a claim, falling back to the original claim if the model output is unusable
def rewrite_and_normalize_claim(claim: str, tokenizer, model, max_new_tokens: int = 180) -> dict:
    try:
        rewritten = rewrite_query_dual(claim, tokenizer, model, max_new_tokens)
        status = "success"
    except Exception as exc:
        # Fail open: a bad rewrite must never stop the pipeline
        rewritten = {"sparse_query": claim, "dense_query": claim, "raw_output": f"[rewrite-fallback] {type(exc).__name__}: {exc}"}
        status = "fallback"
    return {
        "claim": claim,
        "sparse_query": normalize_bm25_query(rewritten["sparse_query"]),
        "dense_query": normalize_dense_query(rewritten["dense_query"]),
        "raw_rewrite_output": rewritten["raw_output"],
        "rewrite_status": status,
    }

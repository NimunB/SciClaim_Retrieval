import json
import re
import time

from sciclaim.config import REWRITE_CACHE_DIR, REWRITE_MODEL_NAME, slugify
from sciclaim.data import normalize_bm25_query, normalize_dense_query
from sciclaim.llm import chat, load_causal_lm

# Short prompt from the submitted coursework ("method_qwen")
SHORT_PROMPT = """
You are assisting a scientific information retrieval pipeline.

Your task is to rewrite the following scientific claim into TWO different retrieval-oriented queries.

Return exactly two fields in valid JSON:

1) sparse_query: short, keyword-focused, BM25-optimized
2) dense_query: one complete natural sentence, semantically faithful to the claim

Global rules:
- keep the original meaning unchanged
- do not hallucinate
- return ONLY valid JSON

Output format:
{{
  "sparse_query": "...",
  "dense_query": "..."
}}

Claim:
{claim}
""".strip()

# Longer prompt used by the original repo, with explicit requirements for each query
DETAILED_PROMPT = """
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

# Relation-preserving prompt with two worked examples, from the coursework ("method_llama")
RELATION_PROMPT = """
You are assisting a scientific information retrieval pipeline.

Your task is to rewrite the following scientific claim into TWO different retrieval-oriented queries.

Return exactly two fields in valid JSON:

1) sparse_query
Purpose:
- optimized for BM25 / sparse lexical retrieval

Requirements:
- short and keyword-focused
- MUST preserve key scientific entities (diseases, treatments, variables)
- MUST explicitly include the MAIN RELATIONSHIP expressed in the claim using words like:
  "reduces", "increases", "associated", "causes", "prevents", "does not", etc.
- include negation or uncertainty if present (e.g., "does not reduce", "may increase")
- remove filler words
- do not add new terms not present in the claim

2) dense_query
Purpose:
- optimized for dense semantic retrieval

Requirements:
- one clear and concise sentence (max 20 words)
- MUST directly state the scientific claim (no background context like "there are discussions")
- MUST clearly express the relationship between entities
- MUST preserve:
  - causality (reduces, causes, prevents)
  - directionality (increase vs decrease)
  - negation (does not, no effect)
  - uncertainty (may, might, suggests)
- remove meta phrases like:
  "there are discussions", "some research suggests", "it is believed"
- do not generalize or weaken the claim
- do not add new facts

Global rules:
- PRESERVE THE EXACT SCIENTIFIC MEANING
- DO NOT drop or alter relationships
- The sparse_query MUST contain an explicit relationship verb (e.g., reduces, increases, does not affect, may reduce). Queries without a relationship verb are invalid.
- DO NOT hallucinate
- DO NOT explain your answer
- return ONLY valid JSON
- DO NOT include any text before or after JSON
- DO NOT say "Here is the output"
- DO NOT explain anything
- Your response MUST start with {{ and end with }}

Output format:
{{
  "sparse_query": "...",
  "dense_query": "..."
}}

Example:

Claim:
Vitamin D may reduce the risk of influenza.

Output:
{{
  "sparse_query": "vitamin d may reduce influenza risk",
  "dense_query": "Vitamin D may reduce the risk of influenza."
}}

Claim:
Aspirin does not prevent stroke.

Output:
{{
  "sparse_query": "aspirin does not prevent stroke",
  "dense_query": "Aspirin does not prevent stroke."
}}

Claim:
{claim}
""".strip()

RELATION_SYSTEM = "You output EXACTLY ONE JSON object. If you generate more than one, your answer is WRONG."

# Each named prompt carries the generation settings it was designed with
PROMPTS = {
    "short": {"template": SHORT_PROMPT, "system": None, "max_new_tokens": 120, "repetition_penalty": None},
    "detailed": {"template": DETAILED_PROMPT, "system": None, "max_new_tokens": 180, "repetition_penalty": None},
    "relation": {"template": RELATION_PROMPT, "system": RELATION_SYSTEM, "max_new_tokens": 200, "repetition_penalty": 1.1},
}


# Build the chat messages for one claim under a named prompt
def build_rewrite_messages(claim: str, prompt: str = "detailed") -> list:
    spec = PROMPTS[prompt]
    messages = [{"role": "system", "content": spec["system"]}] if spec["system"] else []
    messages.append({"role": "user", "content": spec["template"].format(claim=claim)})
    return messages


# Load the rewriting model; it stays on CPU on Macs because Qwen3 crashes on the Apple GPU
def load_rewrite_model(model_name: str = REWRITE_MODEL_NAME):
    return load_causal_lm(model_name, allow_mps=False)


# Return the first complete {...} object that parses and holds both query fields
def extract_first_valid_json(text: str):
    depth, start = 0, None
    for i, char in enumerate(text):
        if char == "{":
            if depth == 0:
                start = i
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                try:
                    parsed = json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict) and "sparse_query" in parsed and "dense_query" in parsed:
                    return parsed
    return None


# Pull the two query fields out of model text that may include extra prose
def extract_json_multi_block(text: str) -> dict:
    # A reply cut off by the token limit may be missing its closing brace
    if text.count("{") > text.count("}"):
        text = text + "}"
    first = extract_first_valid_json(text)
    if first is not None:
        return first
    result = {}
    # Otherwise merge every {...} block, since models sometimes split the fields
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
def rewrite_query_dual(claim: str, tokenizer, model, prompt: str = "detailed") -> dict:
    spec = PROMPTS[prompt]
    generated = chat(
        tokenizer,
        model,
        build_rewrite_messages(claim, prompt),
        spec["max_new_tokens"],
        enable_thinking=False,
        repetition_penalty=spec["repetition_penalty"],
    )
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
def rewrite_and_normalize_claim(claim: str, tokenizer, model, prompt: str = "detailed") -> dict:
    try:
        rewritten = rewrite_query_dual(claim, tokenizer, model, prompt)
        status = "success"
    except ValueError as exc:
        # Unusable model output falls back to the claim; real errors such as running out of memory still stop the run
        rewritten = {"sparse_query": claim, "dense_query": claim, "raw_output": f"[rewrite-fallback] {type(exc).__name__}: {exc}"}
        status = "fallback"
    return {
        "claim": claim,
        "sparse_query": normalize_bm25_query(rewritten["sparse_query"]),
        "dense_query": normalize_dense_query(rewritten["dense_query"]),
        "raw_rewrite_output": rewritten["raw_output"],
        "rewrite_status": status,
    }


# Rewrites claims with one model and prompt, remembering every answer on disk
class Rewriter:
    def __init__(self, model_name: str = REWRITE_MODEL_NAME, prompt: str = "detailed", use_cache: bool = True):
        if prompt not in PROMPTS:
            raise ValueError(f"prompt must be one of {sorted(PROMPTS)}")
        self.model_name = model_name
        self.prompt = prompt
        self.use_cache = use_cache
        self.loaded = None
        # The file name includes a pinned model's revision on purpose: rewrites from another version must not be reused
        self.cache_path = REWRITE_CACHE_DIR / f"{slugify(model_name)}__{prompt}.jsonl"
        self.cache = {}
        # Greedy decoding gives the same rewrite every time, so a cached answer is exact
        if use_cache and self.cache_path.exists():
            with open(self.cache_path, "r", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    self.cache[row["claim"]] = row

    # Load the model only when a claim actually needs rewriting
    def load(self) -> None:
        if self.loaded is None:
            print(f"[load] Rewrite model: {self.model_name}")
            self.loaded = load_rewrite_model(self.model_name)

    def rewrite(self, claim: str) -> dict:
        if claim in self.cache:
            # from_cache tells the caller to add the recorded time back when reporting latency
            return {**self.cache[claim], "from_cache": True}
        self.load()
        start = time.perf_counter()
        row = rewrite_and_normalize_claim(claim, *self.loaded, prompt=self.prompt)
        # Stored with the rewrite so cached runs can still report a realistic latency
        row["rewrite_seconds"] = time.perf_counter() - start
        if self.use_cache:
            self.cache[claim] = row
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return {**row, "from_cache": False}

import json
import re
from pathlib import Path

from sciclaim.config import GENERATOR_MODEL_NAME
from sciclaim.llm import chat, load_causal_lm

SYSTEM_PROMPT = "You are a scientific fact-checking system."

# The model must answer only from the numbered evidence and cite it
USER_PROMPT = """Claim: {claim}
Evidence:
{evidence}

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


# Load the verdict model; it can use the Apple GPU
def load_generator_model(model_name: str = GENERATOR_MODEL_NAME):
    return load_causal_lm(model_name, allow_mps=True)


# Number the evidence documents so the model can cite them as [1], [2], ...
def build_generation_messages(claim: str, top_docs: list) -> list:
    evidence = "\n".join(f"[{i + 1}] {doc['text']}" for i, doc in enumerate(top_docs))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT.format(claim=claim, evidence=evidence)},
    ]


# Read the verdict label from the model output; UNKNOWN means it could not be parsed
def extract_verdict(raw_output: str) -> str:
    # Models sometimes bold the label or join the words with underscores; both still count
    match = re.search(r"Verdict:[\s*]*(SUPPORTS|REFUTES|NOT[ _]ENOUGH[ _]INFO)", raw_output, flags=re.IGNORECASE)
    if not match:
        return "UNKNOWN"
    return match.group(1).strip().upper().replace(" ", "_")


# Return the text under one heading, up to the next heading or the end
def extract_section(raw_output: str, section: str) -> str:
    pattern = rf"{re.escape(section)}:\s*(.*?)(?=\n[A-Z][^\n]*:|$)"
    match = re.search(pattern, raw_output, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else ""


# Generate a verdict for a claim from its evidence documents and parse the answer
def generate_verdict(claim: str, top_docs: list, tokenizer, model, max_new_tokens: int = 512) -> dict:
    raw_output = chat(tokenizer, model, build_generation_messages(claim, top_docs), max_new_tokens)
    return {
        "verdict": extract_verdict(raw_output),
        "evidence_summary": extract_section(raw_output, "Evidence Summary"),
        "reasoning": extract_section(raw_output, "Reasoning"),
        "counter_evidence": extract_section(raw_output, "Counter Evidence"),
        "raw_output": raw_output,
    }


# Derive a gold verdict for every claim from the evidence labels in queries.jsonl
def load_gold_verdicts(queries_path: Path) -> dict:
    gold = {}
    with open(queries_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            # Count how many evidence annotations support or contradict the claim
            labels = [ev.get("label", "").upper() for evs in row.get("metadata", {}).values() for ev in evs]
            support = labels.count("SUPPORT")
            contradict = labels.count("CONTRADICT")
            if support + contradict == 0:
                # No annotated evidence means the corpus cannot settle the claim
                verdict = "NOT_ENOUGH_INFO"
            elif contradict >= support:
                # Ties go to REFUTES, matching the original coursework
                verdict = "REFUTES"
            else:
                verdict = "SUPPORTS"
            gold[str(row["_id"])] = verdict
    return gold

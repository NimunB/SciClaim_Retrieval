# demo/app.py
# Run from project root: python demo/app.py
# Or from demo/: python app.py

import os
import sys

# Project root onto path (same pattern used by all pipeline scripts)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

# config.py sets the four os.environ guards (MPS fallback, Rayon, tokenizers)
# before torch is imported anywhere — must be first project import.
import gc

import config  # noqa: F401  (side-effect: env vars set)

from config import (
    DENSE_DOC_IDS_FILE,
    DENSE_INDEX_FILE,
    DENSE_MODEL_NAME,
    PROCESSED_DATA_PATH,
)

# ── Phase 1: imports that must come before sentence_transformers ──────────────
from pipelines.rewriting.hybrid_rewriting import _hybrid_search_dual, prepare_pipeline
from rewriting.reformulator import REWRITE_MODEL_NAME, load_rewrite_model, rewrite_and_normalize_claim
from generation.generator import GENERATOR_MODEL_NAME, generate_verdict, load_generator_model

# ── Pre-load pipeline resources and generator (rewrite model loaded per-query) ─
print("\n[1/5] Checking pipeline resources (indices, corpus)…")
prepare_pipeline()

# Load rewrite model once to warm the import / weights cache, then free it.
# Per-query it will be reloaded from the warm cache so the generator never
# shares memory with the rewrite model.
print(f"\n[2/5] Warming rewrite model cache: {REWRITE_MODEL_NAME}")
_tok_rw, _mod_rw = load_rewrite_model(REWRITE_MODEL_NAME)
del _tok_rw, _mod_rw
gc.collect()

# sentence_transformers must be imported AFTER Qwen3 to avoid a segfault on
# Python 3.13.  These two imports are intentionally deferred until here.
print("\n[3/5] Loading dense retriever…")
from retrieval.dense_retriever import DenseRetriever  # noqa: E402
from reranking.reranker import load_doc_text_lookup, load_reranker, rerank  # noqa: E402

dense_retriever = DenseRetriever(
    index_path=DENSE_INDEX_FILE,
    doc_ids_path=DENSE_DOC_IDS_FILE,
    prepared_path=PROCESSED_DATA_PATH,
    model_name=DENSE_MODEL_NAME,
)

print("\n[4/5] Loading reranker…")
reranker = load_reranker()

print(f"\n      Loading document text lookup ({PROCESSED_DATA_PATH})…")
doc_text_lookup = load_doc_text_lookup(PROCESSED_DATA_PATH)
print(f"      Loaded {len(doc_text_lookup)} documents.")

print(f"\n[5/5] Loading generator model: {GENERATOR_MODEL_NAME}")
tokenizer_gen, model_gen = load_generator_model(GENERATOR_MODEL_NAME)

print("\n✓ All models ready.  Starting Gradio server…\n")

# ── Gradio (imported last, after all ML models) ───────────────────────────────
import gradio as gr  # noqa: E402

# ── Verdict styling ───────────────────────────────────────────────────────────
_VERDICT_STYLE = {
    "SUPPORTS":        ("#1e7e34", "#e6f4ea", "✓  SUPPORTS"),
    "REFUTES":         ("#c62828", "#fce8e6", "✗  REFUTES"),
    "NOT_ENOUGH_INFO": ("#e65100", "#fff3e0", "?  NOT ENOUGH INFO"),
    "UNKNOWN":         ("#616161", "#f5f5f5", "–  UNKNOWN"),
}


def _verdict_badge(verdict: str) -> str:
    color, bg, label = _VERDICT_STYLE.get(verdict, _VERDICT_STYLE["UNKNOWN"])
    return (
        f'<div style="display:inline-block; padding:14px 36px; border-radius:10px; '
        f'background:{bg}; border:2.5px solid {color}; color:{color}; '
        f'font-size:1.45em; font-weight:700; letter-spacing:0.04em; '
        f'font-family:system-ui,sans-serif;">'
        f'{label}</div>'
    )


def _section(title: str, content: str, open: bool = True) -> str:
    """Render a collapsible <details> section."""
    tag = "open" if open else ""
    return (
        f'<details {tag} style="border:1px solid #e8e8e8; border-radius:10px; '
        f'padding:0; margin-bottom:12px; overflow:hidden;">'
        f'<summary style="padding:12px 18px; font-weight:600; font-size:1em; '
        f'cursor:pointer; background:#f7f7f7; font-family:system-ui,sans-serif; '
        f'list-style:none; display:flex; justify-content:space-between;">'
        f'{title}<span style="color:#aaa;">▾</span></summary>'
        f'<div style="padding:14px 18px; font-family:system-ui,sans-serif; '
        f'line-height:1.65; color:#333; font-size:0.97em;">{content}</div>'
        f'</details>'
    )


def _doc_cards(reranked: list) -> str:
    if not reranked:
        return "<p style='color:#888;'>No documents retrieved.</p>"
    parts = []
    for rank, row in enumerate(reranked, start=1):
        doc_id = str(row["doc_id"])
        cross_s = row.get("cross_score", 0.0)
        hybrid_s = row.get("score", 0.0)
        text = doc_text_lookup.get(doc_id, "")
        snippet = text[:420] + ("…" if len(text) > 420 else "")
        parts.append(
            f'<div style="border:1px solid #e0e0e0; border-radius:8px; '
            f'padding:12px 16px; margin-bottom:10px; background:#fafafa;">'
            f'<div style="margin-bottom:6px;">'
            f'  <span style="font-size:1.05em; font-weight:700; color:#1a73e8;">#{rank}</span>'
            f'  &nbsp;&nbsp;<span style="color:#444; font-weight:600;">Doc {doc_id}</span>'
            f'  &nbsp;&nbsp;<span style="color:#888; font-size:0.86em;">'
            f'Cross-encoder: {cross_s:.4f}&nbsp;|&nbsp;Hybrid: {hybrid_s:.4f}'
            f'  </span>'
            f'</div>'
            f'<div style="color:#555; line-height:1.6; font-size:0.93em;">{snippet}</div>'
            f'</div>'
        )
    return "\n".join(parts)


# ── Main inference function ───────────────────────────────────────────────────
def run_claim(claim: str) -> str:
    """Run the full pipeline and return a single HTML string."""
    claim = (claim or "").strip()
    if not claim:
        return '<p style="color:#999; font-family:system-ui,sans-serif; text-align:center; padding:24px;">Enter a scientific claim above and click <b>Verify Claim</b>.</p>'

    try:
        # 1. Rewrite — load model, rewrite, then free before generation
        tokenizer_rw, model_rw = load_rewrite_model(REWRITE_MODEL_NAME)
        rewrite_info = rewrite_and_normalize_claim(claim, tokenizer_rw, model_rw)
        del tokenizer_rw, model_rw
        gc.collect()
        sparse_q = rewrite_info["sparse_query"]
        dense_q = rewrite_info["dense_query"]

        # 2. Hybrid retrieval
        hybrid_results = _hybrid_search_dual(
            sparse_query=sparse_q,
            dense_query=dense_q,
            k_bm25=20,
            k_dense=20,
            alpha=0.5,
            dense_retriever=dense_retriever,
        )[:20]

        # 3. Rerank → top-3
        reranked = rerank(
            query=claim,
            hybrid_results=hybrid_results,
            doc_text_lookup=doc_text_lookup,
            reranker=reranker,
            top_n=20,
        )[:3]

        top_docs = [
            {"doc_id": row["doc_id"], "text": doc_text_lookup.get(str(row["doc_id"]), "")}
            for row in reranked
        ]

        # 4. Generate verdict
        result = generate_verdict(claim, top_docs, tokenizer_gen, model_gen)

        badge = _verdict_badge(result["verdict"])
        evidence = result.get("evidence_summary") or "No evidence summary generated."
        reasoning = result.get("reasoning") or "No reasoning generated."
        counter = result.get("counter_evidence") or "None"

        html = (
            f'<div style="text-align:center; padding:20px 0 16px 0;">{badge}</div>'
            + _section("Evidence Summary", evidence, open=True)
            + _section("Reasoning", reasoning, open=True)
            + _section("Counter Evidence", counter, open=False)
            + _section("Top-3 Retrieved Documents", _doc_cards(reranked), open=False)
        )
        return html

    except Exception as exc:
        return (
            f'<p style="color:#c62828; font-family:system-ui,sans-serif; padding:12px;">'
            f'<b>Pipeline error:</b> {type(exc).__name__}: {exc}</p>'
        )


# ── Gradio UI ─────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
#claim_input textarea { font-size: 1.05em; }
#verify_btn { min-height: 84px; font-size: 1.1em; }
"""

EXAMPLE_CLAIMS = [
    ["Smoking causes lung cancer."],
    ["Vitamin D supplementation reduces the risk of influenza."],
    ["Aspirin reduces the risk of cardiovascular disease."],
    ["CRISPR-Cas9 can be used to edit the human germline."],
    ["Exercise has no effect on cognitive function in elderly adults."],
]

with gr.Blocks(theme=gr.themes.Soft(), css=CUSTOM_CSS, title="SciClaim Verifier") as demo:
    gr.Markdown(
        """
# SciClaim Verifier
**Verify scientific claims against the [SciFact](https://github.com/allenai/scifact) corpus.**

Enter any scientific claim below. The system will rewrite it into optimised queries,
retrieve the most relevant abstracts using hybrid BM25 + dense retrieval,
rerank them with a cross-encoder, and generate a structured verdict using an instruction-tuned LLM.
        """,
    )

    with gr.Row(equal_height=True):
        claim_input = gr.Textbox(
            label="Scientific Claim",
            placeholder="e.g. Smoking causes lung cancer.",
            lines=3,
            scale=5,
            elem_id="claim_input",
        )
        verify_btn = gr.Button("Verify Claim", variant="primary", scale=1, elem_id="verify_btn")

    gr.Examples(
        examples=EXAMPLE_CLAIMS,
        inputs=claim_input,
        label="Example claims (click to load)",
    )

    # ── Single output component — no duplicate processing indicators ─────────
    result_out = gr.HTML()

    # ── Wire up ───────────────────────────────────────────────────────────────
    verify_btn.click(fn=run_claim, inputs=[claim_input], outputs=[result_out])
    claim_input.submit(fn=run_claim, inputs=[claim_input], outputs=[result_out])


if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)

import html

from sciclaim.config import split_revision

# Colour, background and label for each verdict badge
VERDICT_STYLE = {
    "SUPPORTS": ("#1e7e34", "#e6f4ea", "✓  SUPPORTS"),
    "REFUTES": ("#c62828", "#fce8e6", "✗  REFUTES"),
    "NOT_ENOUGH_INFO": ("#e65100", "#fff3e0", "?  NOT ENOUGH INFO"),
    "UNKNOWN": ("#616161", "#f5f5f5", "–  UNKNOWN"),
}

# How much of each abstract a card shows before it is expanded
SNIPPET_CHARS = 420

CUSTOM_CSS = """
#claim_input textarea { font-size: 1.05em; }
/* Room above the title, so the page does not start against the top edge of the window */
.gradio-container { padding-top: 44px !important; }
/* A normal-height button, centred beside the input box and not stretched to its height */
#verify_btn { font-size: 1.1em; align-self: center; flex-grow: 0; height: auto; min-height: 0; }
"""

# Test-set claims (ids 163, 148, 674, 793, 13) that the default setup answers correctly, citing an abstract
EXAMPLE_CLAIMS = [
    ["Bariatric surgery has a positive impact on mental health."],
    ["Autophagy declines in aged organisms."],
    ["LDL cholesterol has no involvement in the development of cardiovascular disease."],
    ["Mitochondria are uninvolved in apoptosis."],
    ["5% of perinatal mortality is due to low birth weight."],
]

INTRO = """
# SciClaim Verifier
**Verify scientific claims against the [SciFact](https://github.com/allenai/scifact) corpus.**

Enter a scientific claim. The system retrieves the most relevant abstracts, shows the best
three to a language model, and returns a verdict with reasoning that cites them.
"""


# One line saying which search steps and models this running demo was started with
def setup_line(cfg: dict) -> str:
    retriever, generate = cfg["retriever"], cfg["generate"]
    steps = {"bm25": "BM25 keyword search", "dense": "embedding search", "hybrid": "hybrid search (BM25 + embeddings)"}[retriever["type"]]
    if retriever["type"] != "bm25":
        steps += f" with `{split_revision(retriever['dense_model'])[0]}`"
    if cfg["rewrite"]["enabled"]:
        steps = "query rewriting, " + steps
    if cfg["rerank"]["enabled"]:
        steps += f", reranked with `{split_revision(cfg['rerank']['model'])[0]}`"
    return f"Running: {steps}; verdicts from `{split_revision(generate['model'])[0]}`."


# Model and corpus text is untrusted, so escape it before placing it in the page
def safe(text: str) -> str:
    return html.escape(text or "").replace("\n", "<br>")


# The large coloured verdict label at the top of the result
def verdict_badge(verdict: str) -> str:
    color, bg, label = VERDICT_STYLE.get(verdict, VERDICT_STYLE["UNKNOWN"])
    return (
        f'<div style="display:inline-block; padding:14px 36px; border-radius:10px; '
        f'background:{bg}; border:2.5px solid {color}; color:{color}; '
        f'font-size:1.45em; font-weight:700; letter-spacing:0.04em; '
        f'font-family:system-ui,sans-serif;">{label}</div>'
    )


# A collapsible block with a title; content must already be safe HTML
def section(title: str, content: str, is_open: bool = True) -> str:
    return (
        f'<details {"open" if is_open else ""} style="border:1px solid #e8e8e8; border-radius:10px; '
        f'padding:0; margin-bottom:12px; overflow:hidden;">'
        f'<summary style="padding:12px 18px; font-weight:600; font-size:1em; '
        f'cursor:pointer; background:#f7f7f7; font-family:system-ui,sans-serif; '
        f'list-style:none; display:flex; justify-content:space-between;">'
        f'{title}<span style="color:#aaa;">▾</span></summary>'
        f'<div style="padding:14px 18px; font-family:system-ui,sans-serif; '
        f'line-height:1.65; color:#333; font-size:0.97em;">{content}</div>'
        f'</details>'
    )


# One card per evidence document, numbered to match the [n] citations
def doc_cards(evidence: list, corpus: dict) -> str:
    if not evidence:
        return "<p style='color:#888;'>No documents retrieved.</p>"
    parts = []
    for rank, row in enumerate(evidence, start=1):
        doc_id = str(row["doc_id"])
        text = corpus.get(doc_id, {}).get("raw_text", "")
        # Long abstracts start folded; the rest opens with a click, using plain HTML and no script
        body = safe(text[:SNIPPET_CHARS])
        if len(text) > SNIPPET_CHARS:
            body += (
                f'…<details style="margin-top:6px;"><summary style="cursor:pointer; color:#1a73e8;">Show the rest of the abstract</summary>'
                f'<div style="margin-top:6px;">…{safe(text[SNIPPET_CHARS:])}</div></details>'
            )
        # Show the reranker score when reranking ran, and the retrieval score always
        scores = f'Retrieval: {row.get("score", 0.0):.4f}'
        if "cross_score" in row:
            scores = f'Cross-encoder: {row["cross_score"]:.4f}&nbsp;|&nbsp;' + scores
        parts.append(
            f'<div style="border:1px solid #e0e0e0; border-radius:8px; '
            f'padding:12px 16px; margin-bottom:10px; background:#fafafa;">'
            f'<div style="margin-bottom:6px;">'
            f'<span style="font-size:1.05em; font-weight:700; color:#1a73e8;">[{rank}]</span>'
            f'&nbsp;&nbsp;<span style="color:#444; font-weight:600;">Doc {safe(doc_id)}</span>'
            f'&nbsp;&nbsp;<span style="color:#888; font-size:0.86em;">{scores}</span>'
            f'</div>'
            f'<div style="color:#555; line-height:1.6; font-size:0.93em;">{body}</div>'
            f'</div>'
        )
    return "\n".join(parts)


# Turn one pipeline result into the HTML shown under the input box
def render_result(result: dict, corpus: dict) -> str:
    return (
        f'<div style="text-align:center; padding:20px 0 16px 0;">{verdict_badge(result["verdict"])}</div>'
        + section("Evidence Summary", safe(result.get("evidence_summary")) or "No evidence summary generated.")
        + section("Reasoning", safe(result.get("reasoning")) or "No reasoning generated.")
        + section("Counter Evidence", safe(result.get("counter_evidence")) or "None", is_open=False)
        + section("Evidence Documents", doc_cards(result["evidence"], corpus), is_open=False)
    )


# Build the Gradio page around an already-loaded pipeline
def build_demo(verifier):
    import gradio as gr

    # Runs the pipeline for one claim; errors are shown in the page, not raised
    def run_claim(claim: str) -> str:
        claim = (claim or "").strip()
        if not claim:
            return '<p style="color:#999; text-align:center; padding:24px;">Enter a scientific claim above and click <b>Verify Claim</b>.</p>'
        try:
            return render_result(verifier.verify(claim), verifier.corpus)
        except Exception as exc:
            return f'<p style="color:#c62828; padding:12px;"><b>Pipeline error:</b> {safe(type(exc).__name__)}: {safe(str(exc))}</p>'

    with gr.Blocks(title="SciClaim Verifier") as demo:
        gr.Markdown(INTRO)
        gr.Markdown(setup_line(verifier.cfg))
        with gr.Row(equal_height=False):
            claim_input = gr.Textbox(label="Scientific Claim", placeholder="e.g. Smoking causes lung cancer.", lines=3, scale=5, elem_id="claim_input")
            verify_btn = gr.Button("Verify Claim", variant="primary", scale=1, elem_id="verify_btn")
        gr.Examples(examples=EXAMPLE_CLAIMS, inputs=claim_input, label="Example claims (click to load)")
        result_out = gr.HTML()
        # The button and the Enter key both run the same function
        verify_btn.click(fn=run_claim, inputs=[claim_input], outputs=[result_out])
        claim_input.submit(fn=run_claim, inputs=[claim_input], outputs=[result_out])
    return demo


# Start the web server; 0.0.0.0 makes it reachable through a forwarded port on a rented machine
def launch(verifier, port: int = 7860) -> None:
    import gradio as gr

    demo = build_demo(verifier)
    demo.queue()
    # Gradio 6 takes the theme and the page styles here, not when the page is built
    demo.launch(server_name="0.0.0.0", server_port=port, share=False, theme=gr.themes.Soft(), css=CUSTOM_CSS)

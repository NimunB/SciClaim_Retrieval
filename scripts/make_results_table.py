# Build the README results table from the saved runs, so the two can never disagree.
# Usage:  python scripts/make_results_table.py            print the table
#         python scripts/make_results_table.py --write    update README.md between the markers
#         python scripts/make_results_table.py --check    exit with an error if README.md is out of date
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "results" / "runs"
README = REPO_ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"

# Rows appear in this order; runs not listed here are added at the end alphabetically
ORDER = [
    # Keyword search
    "bm25", "bm25_rewrite_detailed",
    # Embedding models, each without and with rewriting
    "dense_minilm", "dense_minilm_rewrite_detailed", "dense_mpnet", "dense_mpnet_rewrite_detailed",
    "dense_multiqa_minilm", "dense_multiqa_minilm_rewrite_detailed", "dense_scibert", "dense_scibert_rewrite_detailed",
    "dense_pubmedbert", "dense_pubmedbert_rewrite_detailed", "dense_mpnet_ft",
    # Hybrid retrieval and fusion
    "hybrid_minilm", "hybrid_mpnet", "hybrid_mpnet_rrf", "hybrid_mpnet_ft",
    # Query rewriting on hybrid retrieval
    "hybrid_mpnet_rewrite_short", "hybrid_mpnet_rewrite_detailed", "hybrid_mpnet_rewrite_relation",
    # Reranking
    "hybrid_mpnet_rerank_minilm", "hybrid_mpnet_ft_rerank_minilm",
    "hybrid_mpnet_ft_rerank_bge_base", "hybrid_mpnet_ft_rerank_bge_large", "hybrid_mpnet_ft_rerank_bge_ft",
    # Verdict generation
    "gen_qwen", "gen_qwen_no_rerank", "gen_llama", "gen_qwen_span", "gen_llama_span", "gen_qwen_span_no_rerank", "gen_default",
]


# Load every saved test-split run, in display order
def load_runs() -> list:
    runs = {}
    for path in RUNS_DIR.glob("*/metrics.json"):
        metrics = json.loads(path.read_text())
        # Only test-split runs belong in the headline table
        if metrics["split"] == "test":
            runs[metrics["name"]] = metrics
    ordered = [n for n in ORDER if n in runs] + sorted(n for n in runs if n not in ORDER)
    return [runs[n] for n in ordered]


# A metric as "0.679 (0.640 to 0.716)"
def cell(m: dict) -> str:
    return f"{m['mean']:.3f} ({m['ci_low']:.3f} to {m['ci_high']:.3f})"


# Retrieval table plus, when verdict runs exist, a verdict table
def build_table(runs: list) -> str:
    lines = [
        "| Run | nDCG@10 (95% CI) | nDCG@3 | Recall@10 | Recall@20 | MRR |",
        "|---|---|---|---|---|---|",
    ]
    for r in runs:
        # A verdict run reuses the search of a retrieval run already listed, so it appears only in the verdict table
        if "verdict" in r:
            continue
        k = r["ranking"]
        lines.append(f"| `{r['name']}` | {cell(k['nDCG@10'])} | {k['nDCG@3']['mean']:.3f} | {k['Recall@10']['mean']:.3f} | {k['Recall@20']['mean']:.3f} | {k['MRR']['mean']:.3f} |")
    verdict_runs = [r for r in runs if "verdict" in r]
    if verdict_runs:
        lines += [
            "",
            "| Run | Verdict accuracy (95% CI) | Supports | Refutes | Not enough info | Unparseable | Citations valid | Seconds per claim |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in verdict_runs:
            v = r["verdict"]
            pc = v["per_class_accuracy"]
            low, high = v["accuracy_ci"]
            lines.append(
                f"| `{r['name']}` | {v['accuracy']:.3f} ({low:.3f} to {high:.3f}) | {pc['SUPPORTS']:.3f} | {pc['REFUTES']:.3f} | "
                f"{pc['NOT_ENOUGH_INFO']:.3f} | {v['unparseable']}/{v['evaluated']} | {v['citations_valid_rate']:.3f} | {r['latency_seconds']['mean']:.2f} |"
            )
    n = runs[0]["n_queries"] if runs else 0
    lines += ["", f"All runs use the {n} SciFact test claims. Each row is generated from `results/runs/<run>/metrics.json`."]
    return "\n".join(lines)


def main() -> None:
    table = build_table(load_runs())
    if len(sys.argv) == 1:
        print(table)
        return
    text = README.read_text(encoding="utf-8")
    if START not in text or END not in text:
        sys.exit(f"README.md has no {START} / {END} markers")
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    updated = f"{before}{START}\n{table}\n{END}{after}"
    if sys.argv[1] == "--check":
        if updated != text:
            sys.exit("README results table is out of date; run: python scripts/make_results_table.py --write")
        print("README results table is up to date.")
    elif sys.argv[1] == "--write":
        README.write_text(updated, encoding="utf-8")
        print("README results table updated.")
    else:
        sys.exit("Unknown option; use --write or --check")


if __name__ == "__main__":
    main()

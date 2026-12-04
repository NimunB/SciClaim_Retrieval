# Compare the three ways of showing evidence to the verdict model on held-out claims, never on the test set.
# Usage:  uv run python scripts/choose_evidence.py     reads results/runs/verdict_*__dev, writes results/tuning/evidence__dev.json
import json
from pathlib import Path

from sciclaim.evaluation import bootstrap_ci, paired_randomization_test

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "results" / "runs"
OUT_PATH = REPO_ROOT / "results" / "tuning" / "evidence__dev.json"

# The three held-out runs, each made from the config of the same name under configs/dev/
RUNS = {"cut_1000": "verdict_full_1000__dev", "uncut": "verdict_full_uncut__dev", "span": "verdict_span__dev"}
LABELS = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
RULE = "the highest held-out accuracy wins, unless its paired test against span gives p >= 0.05, in which case span wins; ties for the highest are broken in the order span, cut_1000, uncut"


# Apply the rule that was fixed before the results were seen
def pick_winner(accuracy: dict, p_against_span: dict) -> tuple:
    best = max(("span", "cut_1000", "uncut"), key=lambda key: accuracy[key])
    if best == "span":
        return "span", "span has the highest held-out accuracy"
    p = p_against_span[best]
    if p >= 0.05:
        return "span", f"{best} has the highest held-out accuracy, but its paired test against span gives p={p:.4f} >= 0.05"
    return best, f"{best} has the highest held-out accuracy and its paired test against span gives p={p:.4f} < 0.05"


# Load one run's saved answers as {query_id: row}
def load_generations(run: str) -> dict:
    with open(RUNS_DIR / run / "generations.jsonl", "r", encoding="utf-8") as f:
        return {row["query_id"]: row for row in map(json.loads, f)}


def main() -> None:
    generations = {key: load_generations(run) for key, run in RUNS.items()}
    query_ids = sorted(generations["span"], key=int)
    # A paired comparison only makes sense if every run answered the same claims
    if any(sorted(rows, key=int) != query_ids for rows in generations.values()):
        raise SystemExit("The three runs cover different claims")
    # 1.0 where the verdict matched the gold label, 0.0 where it did not
    right = {key: [float(rows[q]["predicted_verdict"] == rows[q]["gold_verdict"]) for q in query_ids] for key, rows in generations.items()}

    runs = {}
    for key, run in RUNS.items():
        verdict = json.loads((RUNS_DIR / run / "metrics.json").read_text())["verdict"]
        answers = [generations[key][q]["predicted_verdict"] for q in query_ids]
        runs[key] = {
            "run": run,
            "accuracy": sum(right[key]) / len(query_ids),
            "accuracy_ci": verdict["accuracy_ci"],
            "per_class_counts": verdict["per_class_counts"],
            "confusion": verdict["confusion"],
            "unparseable": verdict["unparseable"],
            "answers": {label: answers.count(label) for label in LABELS + ["UNKNOWN"]},
        }

    paired = {}
    for first, second in (("cut_1000", "uncut"), ("cut_1000", "span"), ("uncut", "span")):
        low, high = bootstrap_ci([b - a for a, b in zip(right[first], right[second])])
        paired[f"{second}_minus_{first}"] = {
            "difference": (sum(right[second]) - sum(right[first])) / len(query_ids),
            "difference_ci": [low, high],
            "p_value": paired_randomization_test(right[first], right[second]),
        }

    p_against_span = {"cut_1000": paired["span_minus_cut_1000"]["p_value"], "uncut": paired["span_minus_uncut"]["p_value"]}
    winner, reason = pick_winner({key: runs[key]["accuracy"] for key in RUNS}, p_against_span)

    print(f"Evidence settings on {len(query_ids)} held-out training claims:")
    for key in RUNS:
        counts = runs[key]["per_class_counts"]
        per_label = "   ".join(f"{label} {counts[label]['correct']}/{counts[label]['total']}" for label in LABELS)
        print(f"  {key:<9} accuracy {runs[key]['accuracy']:.4f}   {per_label}")
    for name, row in paired.items():
        print(f"  {name:<24} {row['difference']:+.4f}   95% CI [{row['difference_ci'][0]:+.4f}, {row['difference_ci'][1]:+.4f}]   p={row['p_value']:.4f}")
    print(f"Rule: {RULE}")
    print(f"The rule picks: {winner} ({reason})")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"split": "dev", "n_queries": len(query_ids), "rule": RULE, "rule_winner": winner, "rule_reason": reason, "runs": runs, "paired": paired}, indent=2) + "\n")
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()

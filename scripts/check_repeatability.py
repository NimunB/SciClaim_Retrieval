# Run saved verdict experiments a second time and check the answers come out the same.
# Usage:  uv run python scripts/check_repeatability.py gen_qwen gen_llama     rerun the named experiments, then compare
#         uv run python scripts/check_repeatability.py --compare-only gen_qwen     compare reruns that already exist
# Reruns go to results/repeatability/ (not committed); the summary goes to results/repeatability_summary.json.
import argparse
import filecmp
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "results" / "runs"
RERUNS_DIR = REPO_ROOT / "results" / "repeatability"
SUMMARY_PATH = REPO_ROOT / "results" / "repeatability_summary.json"


# Load one run's saved answers as {query_id: row}
def load_generations(run_dir: Path) -> dict:
    with open(run_dir / "generations.jsonl", "r", encoding="utf-8") as f:
        return {row["query_id"]: row for row in map(json.loads, f)}


# Scores without the timings, which differ on every run
def metrics_without_timing(run_dir: Path) -> dict:
    metrics = json.loads((run_dir / "metrics.json").read_text())
    metrics.pop("latency_seconds", None)
    return metrics


# Count what differs between a run and its rerun
def compare(name: str) -> dict:
    first_dir, rerun_dir = RUNS_DIR / name, RERUNS_DIR / name
    if not (rerun_dir / "generations.jsonl").exists():
        return {"status": "not rerun"}
    first, rerun = load_generations(first_dir), load_generations(rerun_dir)
    query_ids = sorted(first, key=int)
    # A claim missing from the rerun counts as changed
    changed = lambda field: sum(1 for q in query_ids if first[q][field] != rerun.get(q, {}).get(field))
    return {
        "status": "compared",
        "claims": len(query_ids),
        "verdicts_changed": changed("predicted_verdict"),
        "answers_changed": changed("raw_output"),
        "rankings_identical": filecmp.cmp(first_dir / "run.trec", rerun_dir / "run.trec", shallow=False),
        "metrics_identical": metrics_without_timing(first_dir) == metrics_without_timing(rerun_dir),
        "first_commit": json.loads((first_dir / "env.json").read_text())["commit"],
        "rerun_commit": json.loads((rerun_dir / "env.json").read_text())["commit"],
        "gpu": json.loads((rerun_dir / "env.json").read_text())["gpu"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="names of saved verdict experiments, such as gen_qwen")
    parser.add_argument("--compare-only", action="store_true", help="skip the reruns and compare what is already in results/repeatability/")
    args = parser.parse_args()

    if not args.compare_only:
        # Imported here so comparing existing reruns needs no models
        from sciclaim.runs import load_config, run_experiment, run_name

        for name in args.runs:
            cfg = load_config(REPO_ROOT / "configs" / f"{name}.toml")
            cfg["name"] = run_name(cfg)
            # Same settings as the first run, saved to a separate folder so the first run is left untouched
            run_experiment(cfg, runs_dir=RERUNS_DIR)

    summary = {name: compare(name) for name in args.runs}
    for name, row in summary.items():
        if row["status"] != "compared":
            print(f"  {name}: {row['status']}")
            continue
        print(f"  {name}: verdicts changed {row['verdicts_changed']}/{row['claims']}, answers changed {row['answers_changed']}, metrics identical {row['metrics_identical']}")
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()

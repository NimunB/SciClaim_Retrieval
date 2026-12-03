import json
import platform
import random
import re
import sys
import time
import tomllib
from importlib import metadata
from pathlib import Path

from sciclaim import config
from sciclaim.data import load_queries, query_ids_for_split
from sciclaim.evaluation import bootstrap_ci, evaluate_verdict_accuracy, paired_randomization_test, score_rankings
from sciclaim.pipeline import ClaimVerifier, merge_config, prepare_data, prepare_indexes

# Packages whose versions are recorded with every run
TRACKED_PACKAGES = ["pyserini", "faiss-cpu", "sentence-transformers", "transformers", "torch", "numpy", "pytrec-eval-terrier"]


# Read an experiment config file and fill in every default
def load_config(path) -> dict:
    with open(path, "rb") as f:
        cfg = merge_config(tomllib.load(f))
    # A config without a name is named after its file
    if cfg["name"] == "adhoc":
        cfg["name"] = Path(path).stem
    return cfg


# Folder name for a run: the config name, marked when it is not the full test set
def run_name(cfg: dict) -> str:
    name = cfg["name"]
    if cfg["split"] != "test":
        name += f"__{cfg['split']}"
    if cfg["limit"]:
        name += f"__limit{cfg['limit']}"
    return name


# Current commit, read straight from the .git folder so no git program is needed
def current_commit() -> str:
    git_dir = config.REPO_ROOT / ".git"
    try:
        head = (git_dir / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(" ", 1)[1]
        if (git_dir / ref).exists():
            return (git_dir / ref).read_text().strip()
        # Older refs are stored together in one packed file
        for line in (git_dir / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split(" ", 1)[0]
    except OSError:
        pass
    return "unknown"


# The Hub commit a model name currently points to, or the local path for local models
def model_revision(name: str) -> str:
    repo, pinned = config.split_revision(name)
    if Path(config.resolve_model(repo)).exists():
        return "local"
    # A pinned model is loaded at exactly this revision, so that is what gets recorded
    if pinned:
        return pinned
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(repo).sha
    except Exception:
        return "unknown"


# Record everything needed to explain or repeat a run
def environment_record(cfg: dict) -> dict:
    versions = {}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    gpu = "none"
    try:
        import torch

        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    # Only models this configuration actually uses are listed
    models = {}
    if cfg["retriever"]["type"] in {"dense", "hybrid"}:
        models["dense"] = cfg["retriever"]["dense_model"]
    if cfg["rewrite"]["enabled"]:
        models["rewrite"] = cfg["rewrite"]["model"]
    if cfg["rerank"]["enabled"]:
        models["rerank"] = cfg["rerank"]["model"]
    if cfg["generate"]["enabled"]:
        models["generate"] = cfg["generate"]["model"]
        if cfg["generate"]["evidence"] == "span":
            models["span"] = cfg["generate"]["span_model"]
    return {
        "commit": current_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "gpu": gpu,
        "packages": versions,
        "models": {role: {"name": config.split_revision(name)[0], "revision": model_revision(name)} for role, name in models.items()},
    }


# Write a value as a TOML literal
def toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value))


# Save the full config (defaults included) in the same format it is read in
def dump_config(cfg: dict) -> str:
    lines = [f"{k} = {toml_value(v)}" for k, v in cfg.items() if not isinstance(v, dict)]
    for section, values in cfg.items():
        if isinstance(values, dict):
            lines += ["", f"[{section}]"] + [f"{k} = {toml_value(v)}" for k, v in values.items()]
    return "\n".join(lines) + "\n"


# Citation numbers such as [1] or [2] found in a piece of model text
def cited_numbers(text: str) -> list:
    return sorted({int(n) for n in re.findall(r"\[(\d+)\]", text or "")})


# Mean with a 95% confidence interval, as stored in metrics.json
def summarise(values: list) -> dict:
    low, high = bootstrap_ci(values)
    return {"mean": sum(values) / len(values) if values else 0.0, "ci_low": low, "ci_high": high}


# Value at a percentile of a list, without needing numpy
def percentile(values: list, pct: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(pct / 100 * len(ordered)))] if ordered else 0.0


# Run one experiment and save everything about it under results/runs/<name>/
def run_experiment(cfg: dict, verifier=None, runs_dir: Path = None) -> dict:
    cfg = merge_config(cfg)
    run_dir = (runs_dir or config.RUNS_DIR) / cfg["name"]
    queries = load_queries(config.QUERIES_PATH)
    query_ids, qrels = query_ids_for_split(cfg["split"])
    if cfg["limit"]:
        # A fixed seed makes the sample the same every time
        query_ids = sorted(random.Random(cfg["seed"]).sample(query_ids, min(cfg["limit"], len(query_ids))), key=int)

    # Tests pass in a ready-made pipeline; real runs build one, with any missing indexes
    if verifier is None:
        prepare_data()
        prepare_indexes(cfg["retriever"]["dense_model"] if cfg["retriever"]["type"] != "bm25" else None)
        verifier = ClaimVerifier(cfg)
    generating = cfg["generate"]["enabled"]
    gold_verdicts = {}
    if generating:
        from sciclaim.generation import load_gold_verdicts

        gold_verdicts = load_gold_verdicts(config.QUERIES_PATH)

    # Load the rewriting model before timing starts, so loading never counts as latency; a fully cached run still skips it
    rewriter = getattr(verifier, "rewriter", None)
    if rewriter is not None and any(queries[qid] not in rewriter.cache for qid in query_ids):
        rewriter.load()

    rankings, scores, generations, latencies = {}, {}, [], []
    statuses = {"success": 0, "fallback": 0, "off": 0}
    for i, qid in enumerate(query_ids, start=1):
        start = time.perf_counter()
        out = verifier.verify(queries[qid]) if generating else verifier.search(queries[qid])
        elapsed = time.perf_counter() - start
        # A cached rewrite took no time now; add back the time it took when it was first generated
        if out["rewrite"].get("from_cache"):
            elapsed += out["rewrite"].get("rewrite_seconds", 0.0)
        latencies.append(elapsed)
        statuses[out["rewrite"]["rewrite_status"]] += 1
        rankings[qid] = [str(r["doc_id"]) for r in out["results"]]
        scores[qid] = [r.get("cross_score", r["score"]) for r in out["results"]]
        if generating:
            evidence_ids = [str(r["doc_id"]) for r in out["evidence"]]
            # Count citations only in the reasoning: the required evidence summary lists [1], [2], [3] in every answer
            cited = cited_numbers(f"{out.get('reasoning', '')} {out.get('counter_evidence', '')}")
            generations.append({
                "query_id": qid,
                "claim": queries[qid],
                "gold_verdict": gold_verdicts.get(qid),
                "predicted_verdict": out["verdict"],
                "evidence_doc_ids": evidence_ids,
                "evidence_texts": [d["text"] for d in out["evidence_texts"]],
                "cited": cited,
                # Valid means the reasoning cites something, and every citation points at a document that was provided
                "citations_valid": bool(cited) and all(1 <= n <= len(evidence_ids) for n in cited),
                # True when at least one cited document is labelled relevant for this claim
                "cites_relevant": any(1 <= n <= len(evidence_ids) and evidence_ids[n - 1] in qrels[qid] for n in cited),
                "raw_output": out["raw_output"],
            })
        if i % 25 == 0 or i == len(query_ids):
            print(f"  [{cfg['name']}] {i}/{len(query_ids)} claims done")

    per_query, backend = score_rankings(rankings, {qid: qrels[qid] for qid in query_ids})
    metrics = {
        "name": cfg["name"],
        "split": cfg["split"],
        "n_queries": len(query_ids),
        "metrics_backend": backend,
        "ranking": {name: summarise([per_query[qid][name] for qid in query_ids]) for name in per_query[query_ids[0]]},
        "rewrite_status": statuses,
        "latency_seconds": {"mean": sum(latencies) / len(latencies), "p50": percentile(latencies, 50), "p95": percentile(latencies, 95)},
    }
    if generating:
        accuracy = evaluate_verdict_accuracy(generations, gold_verdicts)
        accuracy["accuracy_ci"] = bootstrap_ci([1.0 if g["predicted_verdict"] == g["gold_verdict"] else 0.0 for g in generations])
        accuracy["unparseable"] = sum(1 for g in generations if g["predicted_verdict"] == "UNKNOWN")
        accuracy["citations_valid_rate"] = sum(g["citations_valid"] for g in generations) / len(generations)
        accuracy["cites_relevant_rate"] = sum(g["cites_relevant"] for g in generations) / len(generations)
        metrics["verdict"] = accuracy

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.toml").write_text(dump_config(cfg), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (run_dir / "env.json").write_text(json.dumps(environment_record(cfg), indent=2) + "\n", encoding="utf-8")
    with open(run_dir / "per_query.jsonl", "w", encoding="utf-8") as f:
        for qid in query_ids:
            f.write(json.dumps({"query_id": qid, **per_query[qid]}) + "\n")
    # Standard TREC run format: query, Q0, document, rank, score, run name
    with open(run_dir / "run.trec", "w", encoding="utf-8") as f:
        for qid in query_ids:
            for rank, (doc_id, score) in enumerate(zip(rankings[qid], scores[qid]), start=1):
                f.write(f"{qid} Q0 {doc_id} {rank} {score:.6f} {cfg['name']}\n")
    if generating:
        with open(run_dir / "generations.jsonl", "w", encoding="utf-8") as f:
            for g in generations:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"Saved run to {run_dir}")
    return metrics


# Load the per-query scores of a saved run as {query_id: {metric: value}}
def load_per_query(run_dir: Path) -> dict:
    rows = {}
    with open(Path(run_dir) / "per_query.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows[row.pop("query_id")] = row
    return rows


# Compare two saved runs claim by claim
def compare_runs(run_a: Path, run_b: Path, metric_names=("nDCG@10", "nDCG@3", "Recall@10", "MRR"), top: int = 10) -> dict:
    a, b = load_per_query(run_a), load_per_query(run_b)
    # Only claims present in both runs can be compared fairly
    shared = sorted(set(a) & set(b), key=int)
    if not shared:
        raise ValueError("The two runs share no claims (different splits?)")
    queries = load_queries(config.QUERIES_PATH)
    table = {}
    for name in metric_names:
        va, vb = [a[q][name] for q in shared], [b[q][name] for q in shared]
        low, high = bootstrap_ci([y - x for x, y in zip(va, vb)])
        table[name] = {
            "a": sum(va) / len(va),
            "b": sum(vb) / len(vb),
            "difference": sum(vb) / len(vb) - sum(va) / len(va),
            "difference_ci": [low, high],
            "p_value": paired_randomization_test(va, vb),
        }
    # The claims where the two runs disagree most show what actually changed
    deltas = sorted(((b[q][metric_names[0]] - a[q][metric_names[0]], q) for q in shared), key=lambda t: (-abs(t[0]), int(t[1])))
    changed = [{"query_id": q, "delta": d, "claim": queries.get(q, "")} for d, q in deltas[:top] if d != 0]
    return {"a": str(run_a), "b": str(run_b), "n_shared": len(shared), "metrics": table, "largest_changes": changed}

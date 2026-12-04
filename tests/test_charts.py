import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "make_charts.py"


# Load the chart script as a module; drawing needs matplotlib but the data functions do not
def load_script():
    spec = importlib.util.spec_from_file_location("make_charts", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# A saved run with the fields the charts read
def fake_run(name: str, verdict: bool = False) -> dict:
    ranking = {f"{m}@{k}": {"mean": 0.5 + k / 100, "ci_low": 0.45, "ci_high": 0.6} for m in ("nDCG", "Recall") for k in (1, 3, 5, 10, 20)}
    run = {"name": name, "split": "test", "n_queries": 300, "ranking": ranking, "latency_seconds": {"mean": 0.2}}
    if verdict:
        row = {"SUPPORTS": 5, "REFUTES": 3, "NOT_ENOUGH_INFO": 2, "UNKNOWN": 0}
        run["verdict"] = {"accuracy": 0.5, "per_class_accuracy": {"SUPPORTS": 0.7, "REFUTES": 0.4, "NOT_ENOUGH_INFO": 0.3}, "confusion": {c: dict(row) for c in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")}}
    return run


# Every run a chart refers to must be an experiment that exists
def test_chart_runs_have_configs():
    charts = load_script()
    configs = {p.stem for p in (SCRIPT.parent.parent / "configs").glob("*.toml")}
    used = {n for n, _, _ in charts.RETRIEVAL_ROWS} | {n for n, _ in charts.RERANKER_ROWS} | {n for n, _ in charts.CURVE_ROWS}
    used |= {x for _, a, b in charts.REWRITE_ROWS for x in (a, b)} | {n for n, _ in charts.VERDICT_RUNS} | {n for n, _ in charts.LATENCY_ROWS}
    assert used <= configs


# Charts must cope with only some runs existing, since results arrive phase by phase
def test_chart_data_with_partial_runs():
    charts = load_script()
    runs = {name: fake_run(name) for name in ("bm25", "dense_minilm", "hybrid_mpnet")}
    runs["gen_qwen"] = fake_run("gen_qwen", verdict=True)
    assert [r["label"] for r in charts.retrieval_data(runs)] == ["BM25 (keyword)", "MiniLM", "BM25 + MPNet"]
    assert charts.rewrite_data(runs) == []
    assert charts.curve_data(runs, charts.CURVE_ROWS, charts.CUTOFFS)[0]["nDCG"] == [0.51, 0.53, 0.55, 0.6, 0.7]
    assert charts.verdict_data(runs) == [{"label": "Qwen", "values": [0.5, 0.7, 0.4, 0.3]}]
    # The no-reranker verdict run sits next to the run it is compared with
    runs["gen_qwen_no_rerank"] = fake_run("gen_qwen_no_rerank", verdict=True)
    assert [s["label"] for s in charts.verdict_data(runs)] == ["Qwen", "Qwen, no reranker"]
    assert len(charts.SERIES_COLOURS) >= len(charts.VERDICT_RUNS)
    assert charts.confusion_data(runs)[0]["rows"][0] == [5, 3, 2, 0]
    assert charts.latency_data(runs) == [{"label": "BM25", "seconds": 0.2, "quality": 0.53}]


# Training and tuning records are read in the two formats the trainers write
def test_training_and_fusion_data(tmp_path):
    charts = load_script()
    (tmp_path / "dense").mkdir()
    (tmp_path / "dense" / "training.json").write_text(json.dumps({"dev_before": {"nDCG@10": 0.6}, "dev_per_epoch": [{"epoch": 1, "nDCG@10": 0.7}], "loss_log": [{"loss": 1.0}, {"loss": 0.5}]}))
    (tmp_path / "rerank").mkdir()
    (tmp_path / "rerank" / "training.json").write_text(json.dumps({"dev_ndcg@3_before": 0.5, "per_epoch": [{"epoch": 1, "mean_loss": 0.3, "dev_ndcg@3": 0.6}], "loss_log": [{"epoch": 1, "step": 25, "loss": 0.4}]}))
    (tmp_path / "final").mkdir()
    (tmp_path / "final" / "training.json").write_text(json.dumps({"dev_before": {}, "dev_per_epoch": [], "loss_log": [{"loss": 0.9}]}))
    panels = {p["name"]: p for p in charts.training_data(tmp_path)}
    assert panels["dense"]["held_out"] == [0.6, 0.7] and panels["dense"]["metric"] == "nDCG@10"
    assert panels["rerank"]["held_out"] == [0.5, 0.6] and panels["rerank"]["metric"] == "nDCG@3"
    assert panels["final"]["held_out"] == [] and panels["final"]["loss"] == [0.9]

    (tmp_path / "fusion__m.json").write_text(json.dumps({"dense_model": "org/m", "n_queries": 162, "results": {"rrf": {"nDCG@10": 0.7}, "weighted alpha=0.5": {"nDCG@10": 0.72}, "weighted alpha=0.0": {"nDCG@10": 0.6}}}))
    fusion = charts.fusion_data(tmp_path)[0]
    assert fusion == {"model": "m", "n": 162, "alphas": [0.0, 0.5], "scores": [0.6, 0.72], "rrf": 0.7}

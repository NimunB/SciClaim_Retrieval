import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "smoke"
# Small public models, pinned, so the whole pipeline runs on a CPU in about a minute and a half
DENSE_MODEL = "sentence-transformers-testing/stsb-bert-tiny-safetensors@f3cb857cba53019a20df283396bcca179cf051a4"
GENERATOR_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct@12fd25f77366fa6b3b4b768ec3050bf629380bac"
LABELS = {"SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "UNKNOWN"}

# Builds both indexes over the fixture corpus, then runs a search experiment and a verdict experiment
DRIVER = """
import sys
from sciclaim import config
from sciclaim.data import preprocess_corpus
from sciclaim.pipeline import ClaimVerifier, prepare_indexes
from sciclaim.runs import run_experiment

retriever = {"type": "hybrid", "dense_model": sys.argv[1], "k": 10}
search = {"name": "smoke_search", "retriever": retriever}
# A verdict takes about half a minute on a CPU, so only two claims get one
verdicts = {"name": "smoke_verdicts", "limit": 2, "retriever": retriever, "generate": {"enabled": True, "model": sys.argv[2]}}
preprocess_corpus(config.CORPUS_PATH, config.PROCESSED_DATA_PATH)
prepare_indexes(sys.argv[1])
verifier = ClaimVerifier(verdicts)
# Passing the pipeline in skips the SciFact download and its checksum check
for cfg in (search, verdicts):
    run_experiment(cfg, verifier=verifier, runs_dir=config.DATA_DIR / "runs")
"""


# The reason this machine cannot run the smoke test, or None if it can
def missing_requirement():
    for module in ("pyserini", "faiss", "sentence_transformers", "transformers", "torch"):
        if importlib.util.find_spec(module) is None:
            return f"{module} is not installed (the full environment is needed: `uv sync`)"
    if shutil.which("java") is None:
        return "Java is not on PATH (BM25 needs Java 21)"
    return None


# Search, fusion, verdict generation, parsing and saving, end to end on 50 made-up abstracts
def test_pipeline_end_to_end_on_fixture(tmp_path):
    reason = missing_requirement()
    if reason:
        pytest.skip(reason)
    shutil.copytree(FIXTURE, tmp_path / "scifact")
    # A separate process, so the data folder can be redirected and the GPU hidden before anything loads
    env = {**os.environ, "SCICLAIM_DATA_DIR": str(tmp_path), "CUDA_VISIBLE_DEVICES": ""}
    # On a machine with very many cores the default thread count makes small models slower, not faster
    env.setdefault("OMP_NUM_THREADS", "8")
    result = subprocess.run([sys.executable, "-c", DRIVER, DENSE_MODEL, GENERATOR_MODEL], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]

    search_dir, verdict_dir = tmp_path / "runs" / "smoke_search", tmp_path / "runs" / "smoke_verdicts"
    assert sorted(p.name for p in search_dir.iterdir()) == ["config.toml", "env.json", "metrics.json", "per_query.jsonl", "run.trec"]
    assert sorted(p.name for p in verdict_dir.iterdir()) == ["config.toml", "env.json", "generations.jsonl", "metrics.json", "per_query.jsonl", "run.trec"]
    # No GPU was visible, so everything ran on the CPU
    assert json.loads((verdict_dir / "env.json").read_text())["gpu"] == "none"
    metrics = json.loads((search_dir / "metrics.json").read_text())
    assert metrics["n_queries"] == 4
    # Each claim shares its key words with its one relevant abstract, so search must find it
    assert metrics["ranking"]["Recall@10"]["mean"] == 1.0
    assert json.loads((verdict_dir / "metrics.json").read_text())["verdict"]["evaluated"] == 2
    rows = [json.loads(line) for line in (verdict_dir / "generations.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    for row in rows:
        # A model this small rarely follows the answer format; that must come out as UNKNOWN, not as an error
        assert row["predicted_verdict"] in LABELS
        assert row["gold_verdict"] in LABELS - {"UNKNOWN"}
        assert len(row["evidence_doc_ids"]) == 3
        assert row["raw_output"].strip()

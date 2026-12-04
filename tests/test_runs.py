import json

import pytest

from sciclaim import config
from sciclaim.pipeline import merge_config
from sciclaim.runs import compare_runs, run_experiment, run_name


# Runs on other splits or on a sample must not land in the full test run's folder
def test_run_name():
    assert run_name(merge_config({"name": "bm25"})) == "bm25"
    assert run_name(merge_config({"name": "bm25", "split": "dev"})) == "bm25__dev"
    assert run_name(merge_config({"name": "bm25", "limit": 50})) == "bm25__limit50"


# A stand-in pipeline that returns the first relevant document at a fixed rank
class StubVerifier:
    def __init__(self, qrels, lookup, rank):
        self.qrels, self.lookup, self.rank = qrels, lookup, rank

    def search(self, claim):
        docs = [f"x{i}" for i in range(19)]
        docs.insert(self.rank, sorted(self.qrels[self.lookup[claim]])[0])
        return {"rewrite": {"rewrite_status": "off"}, "results": [{"doc_id": d, "score": 1.0 / (i + 1)} for i, d in enumerate(docs)]}

    # The evidence summary always lists [1] [2] [3]; only the reasoning's citations should count
    def verify(self, claim):
        out = self.search(claim)
        top = out["results"][:3]
        raw = "Verdict: SUPPORTS\nEvidence Summary:\n[1] a\n[2] b\n[3] c\nReasoning:\nBecause [2].\nCounter Evidence:\nNone"
        return {**out, "verdict": "SUPPORTS", "reasoning": "Because [2].", "counter_evidence": "None", "raw_output": raw, "evidence": top, "evidence_texts": [{"doc_id": r["doc_id"], "text": "t"} for r in top]}


# The data files are not in the repo, so these tests run only where SciFact has been downloaded
needs_data = pytest.mark.skipif(not config.QUERIES_PATH.exists(), reason="SciFact not downloaded; run `sciclaim data` first")


@needs_data
def test_run_folder_and_compare(tmp_path):
    from sciclaim.data import load_queries, query_ids_for_split

    ids, qrels = query_ids_for_split("test")
    queries = load_queries(config.QUERIES_PATH)
    lookup = {queries[q]: q for q in ids}
    for name, rank in (("first", 0), ("second", 1)):
        metrics = run_experiment({"name": name, "limit": 20}, verifier=StubVerifier(qrels, lookup, rank), runs_dir=tmp_path)
        assert metrics["n_queries"] == 20
    # The relevant document at rank 1 gives a reciprocal rank of exactly 1
    assert json.loads((tmp_path / "first" / "metrics.json").read_text())["ranking"]["MRR"]["mean"] == pytest.approx(1.0)
    assert sorted(p.name for p in (tmp_path / "first").iterdir()) == ["config.toml", "env.json", "metrics.json", "per_query.jsonl", "run.trec"]
    result = compare_runs(tmp_path / "first", tmp_path / "second")
    assert result["n_shared"] == 20
    assert result["metrics"]["MRR"]["difference"] == pytest.approx(-0.5)
    assert result["metrics"]["MRR"]["p_value"] < 0.01


@needs_data
def test_citations_come_from_reasoning(tmp_path):
    from sciclaim.data import load_queries, query_ids_for_split

    ids, qrels = query_ids_for_split("test")
    queries = load_queries(config.QUERIES_PATH)
    lookup = {queries[q]: q for q in ids}
    # The relevant document is evidence [1], but the reasoning cites only [2]
    metrics = run_experiment({"name": "gen", "limit": 10, "generate": {"enabled": True}}, verifier=StubVerifier(qrels, lookup, 0), runs_dir=tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "gen" / "generations.jsonl").read_text().splitlines()]
    assert all(row["cited"] == [2] for row in rows)
    assert metrics["verdict"]["citations_valid_rate"] == 1.0
    assert metrics["verdict"]["cites_relevant_rate"] == 0.0
    assert sum(sum(r.values()) for r in metrics["verdict"]["confusion"].values()) == 10


# A stand-in rewriter that records whether its model was loaded
class StubRewriter:
    def __init__(self, cache):
        self.cache, self.loads = cache, 0

    def load(self):
        self.loads += 1


# The rewriting model loads before timing starts, and only when some claim still needs rewriting
@needs_data
def test_rewriter_loads_before_timing_only_when_needed(tmp_path):
    from sciclaim.data import load_queries, query_ids_for_split

    ids, qrels = query_ids_for_split("test")
    queries = load_queries(config.QUERIES_PATH)
    lookup = {queries[q]: q for q in ids}
    for name, cache, expected_loads in (("uncached", {}, 1), ("cached", {claim: {} for claim in lookup}, 0)):
        verifier = StubVerifier(qrels, lookup, 0)
        verifier.rewriter = StubRewriter(cache)
        run_experiment({"name": name, "limit": 5}, verifier=verifier, runs_dir=tmp_path)
        assert verifier.rewriter.loads == expected_loads

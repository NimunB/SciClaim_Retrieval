import pytest

from sciclaim import config


# BM25 on SciFact has a published score; reproducing it proves the data, index and metrics are right
def test_bm25_matches_published_score():
    pytest.importorskip("pyserini", reason="pyserini is not installed (the full environment and Java 21 are needed)")
    if not config.BM25_INDEX_DIR.exists():
        pytest.skip("BM25 index not built (needs the SciFact download and Java 21); run `sciclaim index` first")
    from sciclaim.data import load_queries, query_ids_for_split
    from sciclaim.evaluation import evaluate_ranking, macro_average
    from sciclaim.retrieval.bm25 import BM25Retriever

    queries = load_queries(config.QUERIES_PATH)
    query_ids, qrels = query_ids_for_split("test")
    bm25 = BM25Retriever()
    per_query = [evaluate_ranking([r["doc_id"] for r in bm25.retrieve(queries[q], k=20)], qrels[q]) for q in query_ids]
    # Pyserini's published BM25 nDCG@10 for SciFact is 0.679
    assert macro_average(per_query)["nDCG@10"] == pytest.approx(0.679, abs=0.002)

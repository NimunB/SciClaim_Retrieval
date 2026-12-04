import pytest

from sciclaim.retrieval.hybrid import fuse_rrf, fuse_weighted, minmax_normalize


def test_minmax_normalize():
    assert minmax_normalize({"a": 10.0, "b": 5.0, "c": 0.0}) == {"a": 1.0, "b": 0.5, "c": 0.0}
    # Equal scores carry no ordering, so they all become 1
    assert minmax_normalize({"a": 3.0, "b": 3.0}) == {"a": 1.0, "b": 1.0}
    assert minmax_normalize({}) == {}


# A document found by both retrievers should beat one found by only one
def test_weighted_fusion_rewards_agreement():
    bm25 = [{"doc_id": "both", "score": 9.0}, {"doc_id": "sparse_only", "score": 10.0}, {"doc_id": "low", "score": 1.0}]
    dense = [{"doc_id": "both", "score": 0.8}, {"doc_id": "dense_only", "score": 0.9}, {"doc_id": "low2", "score": 0.1}]
    fused = fuse_weighted(bm25, dense, alpha=0.5)
    assert fused[0]["doc_id"] == "both"
    assert fused[0]["score"] == pytest.approx(0.5 * (8 / 9) + 0.5 * (0.7 / 0.8))


# alpha=1 is BM25 alone and alpha=0 is dense alone
def test_weighted_fusion_extremes():
    bm25 = [{"doc_id": "a", "score": 2.0}, {"doc_id": "b", "score": 1.0}]
    dense = [{"doc_id": "b", "score": 0.9}, {"doc_id": "a", "score": 0.1}]
    assert fuse_weighted(bm25, dense, alpha=1.0)[0]["doc_id"] == "a"
    assert fuse_weighted(bm25, dense, alpha=0.0)[0]["doc_id"] == "b"


# Equal scores must always come out in the same order
def test_ties_are_deterministic():
    bm25 = [{"doc_id": "z", "score": 1.0}, {"doc_id": "y", "score": 0.0}]
    dense = [{"doc_id": "a", "score": 1.0}, {"doc_id": "b", "score": 0.0}]
    assert [r["doc_id"] for r in fuse_weighted(bm25, dense)] == ["a", "z", "b", "y"]


def test_rrf():
    bm25 = [{"doc_id": "a", "score": 5.0}, {"doc_id": "b", "score": 4.0}]
    dense = [{"doc_id": "b", "score": 0.9}, {"doc_id": "c", "score": 0.8}]
    fused = fuse_rrf(bm25, dense)
    assert fused[0]["doc_id"] == "b"
    assert fused[0]["score"] == pytest.approx(1 / 62 + 1 / 61)

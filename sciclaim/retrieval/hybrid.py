# Rescale a {doc_id: score} dict to the range [0, 1]
def minmax_normalize(scores: dict) -> dict:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    # If every score is equal there is no ordering to preserve
    if hi == lo:
        return {doc_id: 1.0 for doc_id in scores}
    return {doc_id: (s - lo) / (hi - lo) for doc_id, s in scores.items()}


# Weighted score fusion: final = alpha * bm25 + (1 - alpha) * dense
def fuse_weighted(bm25_results: list, dense_results: list, alpha: float = 0.5) -> list:
    # BM25 and cosine scores live on different scales, so normalise each list first
    bm25_norm = minmax_normalize({r["doc_id"]: r["score"] for r in bm25_results})
    dense_norm = minmax_normalize({r["doc_id"]: r["score"] for r in dense_results})
    fused = []
    for doc_id in set(bm25_norm) | set(dense_norm):
        # A document missing from one list contributes zero from that side
        b = bm25_norm.get(doc_id, 0.0)
        d = dense_norm.get(doc_id, 0.0)
        fused.append({"doc_id": doc_id, "score": alpha * b + (1.0 - alpha) * d, "bm25_score": b, "dense_score": d})
    # Break score ties by doc_id so the ranking is identical on every run
    fused.sort(key=lambda r: (-r["score"], r["doc_id"]))
    return fused


# Reciprocal rank fusion: each list contributes 1 / (60 + rank), so no score scaling is needed
def fuse_rrf(bm25_results: list, dense_results: list, rank_constant: int = 60) -> list:
    bm25_rank = {r["doc_id"]: rank for rank, r in enumerate(bm25_results, start=1)}
    dense_rank = {r["doc_id"]: rank for rank, r in enumerate(dense_results, start=1)}
    fused = []
    for doc_id in set(bm25_rank) | set(dense_rank):
        b = 1.0 / (rank_constant + bm25_rank[doc_id]) if doc_id in bm25_rank else 0.0
        d = 1.0 / (rank_constant + dense_rank[doc_id]) if doc_id in dense_rank else 0.0
        fused.append({"doc_id": doc_id, "score": b + d, "bm25_score": b, "dense_score": d})
    # Break score ties by doc_id so the ranking is identical on every run
    fused.sort(key=lambda r: (-r["score"], r["doc_id"]))
    return fused


# Runs both retrievers and fuses their results
class HybridRetriever:
    def __init__(self, bm25, dense, alpha: float = 0.5, k_bm25: int = 20, k_dense: int = 20, fusion: str = "weighted"):
        if fusion not in {"weighted", "rrf"}:
            raise ValueError("fusion must be 'weighted' or 'rrf'")
        self.fusion = fusion
        self.bm25 = bm25
        self.dense = dense
        self.alpha = alpha
        self.k_bm25 = k_bm25
        self.k_dense = k_dense

    # The two queries differ only when query rewriting produced separate versions
    def retrieve(self, sparse_query: str, dense_query: str = None, k: int = 20) -> list:
        dense_query = dense_query if dense_query is not None else sparse_query
        bm25_results = self.bm25.retrieve(sparse_query, k=self.k_bm25)
        dense_results = self.dense.retrieve(dense_query, k=self.k_dense)
        if self.fusion == "rrf":
            return fuse_rrf(bm25_results, dense_results)[:k]
        return fuse_weighted(bm25_results, dense_results, self.alpha)[:k]

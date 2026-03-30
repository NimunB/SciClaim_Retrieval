import numpy as np

def minmax_normalize(score_dict: dict) -> dict:
    """Normalize a {doc_id: score} dict to [0, 1]."""
    if not score_dict:
        return {}
    values = np.array(list(score_dict.values()), dtype=np.float32)
    min_v, max_v = values.min(), values.max()
    if max_v == min_v:
        return {k: 1.0 for k in score_dict}
    return {k: float((v - min_v) / (max_v - min_v)) for k, v in score_dict.items()}


def hybrid_search(query, bm25_searcher, dense_search_fn,
                  k_bm25=20, k_dense=20, alpha=0.5):
    """
    Weighted score fusion hybrid retrieval.
    final_score = alpha * bm25_norm + (1 - alpha) * dense_norm

    Returns list of (doc_id, final_score, bm25_norm, dense_norm)
    sorted by final_score descending.
    """
    # --- BM25 ---
    hits = bm25_searcher.search(query, k_bm25)
    bm25_scores = {str(h.docid): float(h.score) for h in hits}

    # --- Dense ---
    dense_scores = dense_search_fn(query, k=k_dense)  # returns {doc_id: score}

    # --- Normalize ---
    bm25_norm  = minmax_normalize(bm25_scores)
    dense_norm = minmax_normalize(dense_scores)

    # --- Fuse ---
    all_ids = set(bm25_norm.keys()) | set(dense_norm.keys())
    fused = []
    for doc_id in all_ids:
        b = bm25_norm.get(doc_id, 0.0)
        d = dense_norm.get(doc_id, 0.0)
        fused.append((doc_id, alpha * b + (1 - alpha) * d, b, d))

    fused.sort(key=lambda x: x[1], reverse=True)
    return fused
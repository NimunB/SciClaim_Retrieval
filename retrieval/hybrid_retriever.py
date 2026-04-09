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


def hybrid_retrieve(
    query: str,
    bm25_index_dir: str,
    dense_index_path: str,
    dense_doc_ids_path: str,
    prepared_path: str,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    k: int = 20,
    k_bm25: int = 100,
    k_dense: int = 100,
    alpha: float = 0.5,
    dense_retriever=None,
) -> list:
    """
    Path-based hybrid retrieval: BM25 + dense score fusion.

    Retrieves k_bm25 candidates from BM25 and k_dense from dense,
    normalizes both score sets to [0,1], fuses with weighted sum,
    and returns the top-k results.

    final_score = alpha * bm25_norm + (1 - alpha) * dense_norm

    Pass a pre-loaded DenseRetriever via dense_retriever to avoid
    reloading the model and index on every call.
    """
    from retrieval.bm25_retriever import bm25_retrieve
    from retrieval.dense_retriever import dense_retrieve, build_doc_lookup

    print("[hybrid] Running BM25...")
    bm25_results = bm25_retrieve(query, bm25_index_dir, k=k_bm25)
    bm25_scores = {r["doc_id"]: r["score"] for r in bm25_results}

    print("[hybrid] Running dense...")
    if dense_retriever is not None:
        dense_results = dense_retriever.retrieve(query, k=k_dense)
    else:
        dense_results = dense_retrieve(
            query=query,
            index_path=dense_index_path,
            doc_ids_path=dense_doc_ids_path,
            prepared_path=prepared_path,
            model_name=model_name,
            k=k_dense,
        )
    dense_scores = {r["doc_id"]: r["score"] for r in dense_results}

    print("[hybrid] Fusing scores...")
    bm25_norm = minmax_normalize(bm25_scores)
    dense_norm = minmax_normalize(dense_scores)

    all_ids = set(bm25_norm.keys()) | set(dense_norm.keys())
    fused = []
    for doc_id in all_ids:
        b = bm25_norm.get(doc_id, 0.0)
        d = dense_norm.get(doc_id, 0.0)
        fused.append((doc_id, alpha * b + (1 - alpha) * d, b, d))

    fused.sort(key=lambda x: x[1], reverse=True)
    fused = fused[:k]

    doc_lookup = build_doc_lookup(prepared_path)

    results = []
    for doc_id, score, bm25_s, dense_s in fused:
        meta = doc_lookup.get(doc_id, {})
        results.append({
            "doc_id": doc_id,
            "score": score,
            "bm25_score": bm25_s,
            "dense_score": dense_s,
            "title": meta.get("title", ""),
            "snippet": meta.get("snippet", "")[:300],
        })

    return results

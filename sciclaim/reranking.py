from sciclaim.config import RERANKER_MODEL_NAME, get_device, resolve_model, split_revision


# Load a cross-encoder, which scores a (claim, document) pair jointly
def load_reranker(model_name: str = RERANKER_MODEL_NAME):
    # Imported here so commands that never rerank start instantly
    from sentence_transformers import CrossEncoder

    # A pinned name carries its Hub revision after an "@"
    repo, revision = split_revision(model_name)
    return CrossEncoder(resolve_model(repo), device=get_device(), revision=revision)


# Rescore the top candidates with the cross-encoder and sort by its score
def rerank(query: str, candidates: list, corpus: dict, reranker, top_n: int = 20) -> list:
    candidates = candidates[:top_n]
    if not candidates:
        return []
    # The cross-encoder reads the claim and the full document text together
    pairs = [(query, corpus.get(str(row["doc_id"]), {}).get("raw_text", "")) for row in candidates]
    cross_scores = reranker.predict(pairs)
    # Keep the earlier retrieval scores alongside the new one for inspection
    reranked = [{**row, "cross_score": float(score)} for row, score in zip(candidates, cross_scores)]
    # Break score ties by doc_id so the ranking is identical on every run
    reranked.sort(key=lambda r: (-r["cross_score"], str(r["doc_id"])))
    return reranked

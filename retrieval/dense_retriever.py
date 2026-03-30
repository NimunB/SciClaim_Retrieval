import json, numpy as np

def load_dense_texts(prepared_path: str):
    """Returns (doc_ids, dense_texts) lists in corpus order."""
    doc_ids, dense_texts = [], []
    with open(prepared_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            doc_ids.append(d["doc_id"])
            dense_texts.append(d["dense_text"])
    return doc_ids, dense_texts

def build_faiss_index(embeddings):
    """Build a cosine-similarity FAISS index from L2-normalized embeddings."""
    import faiss
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"FAISS index: {index.ntotal} vectors, dim={dim}")
    return index

def encode_corpus(dense_texts, model_name="sentence-transformers/all-MiniLM-L6-v2", batch_size=64):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        dense_texts, batch_size=batch_size,
        show_progress_bar=True, convert_to_numpy=True,
        normalize_embeddings=True
    )
    return model, embeddings

def dense_retrieve(query: str, model, index, doc_ids, k: int = 100):
    """Return list of {doc_id, score} dicts."""
    q_emb = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)
    scores, idxs = index.search(q_emb, k)
    return [{"doc_id": doc_ids[i], "score": float(s)} for s, i in zip(scores[0], idxs[0])]

def dense_search_dict(query: str, model, index, doc_ids, k: int = 20) -> dict:
    """Return dense results as {doc_id: score} — ready for fusion."""
    q_emb = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)
    scores, idxs = index.search(q_emb, k)
    # handle both 1D and 2D FAISS output
    scores = scores[0] if len(scores.shape) == 2 else scores
    idxs   = idxs[0]   if len(idxs.shape) == 2   else idxs
    return {str(doc_ids[i]): float(s) for s, i in zip(scores, idxs)}
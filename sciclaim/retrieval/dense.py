import json
from pathlib import Path

from sciclaim.config import DENSE_MODEL_NAME, dense_index_dir, get_device, resolve_model, split_revision
from sciclaim.data import normalize_dense_query


# Load a sentence-embedding model onto the best available device
def load_dense_model(model_name: str):
    # Imported here so commands that never embed text start instantly
    from sentence_transformers import SentenceTransformer

    # A pinned name carries its Hub revision after an "@"
    repo, revision = split_revision(model_name)
    return SentenceTransformer(resolve_model(repo), device=get_device(), revision=revision)


# Embed every document and save an exact-search FAISS index for one model
def build_dense_index(prepared_path: Path, model_name: str = DENSE_MODEL_NAME, batch_size: int = 64) -> None:
    import faiss
    import numpy as np

    # Read documents in file order; position in the index maps back to doc_id
    doc_ids, texts = [], []
    with open(prepared_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            doc_ids.append(str(d["doc_id"]))
            texts.append(d["dense_text"])
    if not doc_ids:
        raise ValueError(f"No documents found in {prepared_path}")

    print(f"[dense] Encoding {len(doc_ids)} documents with {model_name}")
    model = load_dense_model(model_name)
    # Unit-length vectors make inner product equal to cosine similarity
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    # A flat index compares against every vector: exact results, fine for 5k documents
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    out_dir = dense_index_dir(model_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_dir / "index.faiss"))
    # Plain JSON for the id mapping, so the file is readable and safe to load
    with open(out_dir / "doc_ids.json", "w", encoding="utf-8") as f:
        json.dump(doc_ids, f)
    print(f"[dense] Saved {index.ntotal} vectors to {out_dir}")


# True when both files of a model's index exist
def dense_index_exists(model_name: str) -> bool:
    out_dir = dense_index_dir(model_name)
    return (out_dir / "index.faiss").exists() and (out_dir / "doc_ids.json").exists()


# Embedding retriever; loads the model and index once and reuses them for every query
class DenseRetriever:
    def __init__(self, model_name: str = DENSE_MODEL_NAME):
        import faiss

        if not dense_index_exists(model_name):
            raise FileNotFoundError(f"Dense index for {model_name} not found. Run `sciclaim index` first.")
        out_dir = dense_index_dir(model_name)
        self.index = faiss.read_index(str(out_dir / "index.faiss"))
        with open(out_dir / "doc_ids.json", "r", encoding="utf-8") as f:
            self.doc_ids = json.load(f)
        self.model = load_dense_model(model_name)

    # Return the top-k documents as [{doc_id, score}], best first
    def retrieve(self, query: str, k: int = 20) -> list:
        import numpy as np

        q_emb = self.model.encode([normalize_dense_query(query)], normalize_embeddings=True, convert_to_numpy=True)
        scores, idxs = self.index.search(np.asarray(q_emb, dtype=np.float32), k)
        # FAISS pads with -1 when fewer than k vectors exist
        return [{"doc_id": self.doc_ids[i], "score": float(s)} for s, i in zip(scores[0], idxs[0]) if i != -1]

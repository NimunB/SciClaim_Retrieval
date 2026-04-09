import json
import os
import pickle
from typing import List, Dict

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_device


def load_dense_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """
    Load the dense encoder used in the notebook.
    """
    model = SentenceTransformer(model_name, device=get_device())
    return model


def load_dense_corpus(prepared_path: str):
    """
    Load doc_ids and dense_text from the prepared SciFact file.
    Matches the notebook logic exactly.
    """
    doc_ids = []
    dense_texts = []

    with open(prepared_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            doc_ids.append(d["doc_id"])
            dense_texts.append(d["dense_text"])

    return doc_ids, dense_texts


def build_dense_index(
    prepared_path: str,
    index_path: str,
    doc_ids_path: str,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 64
):
    """
    Build FAISS dense index from the prepared corpus.
    This follows the notebook:
      - load dense_text
      - encode with normalize_embeddings=True
      - build IndexFlatIP
      - save index + doc_ids mapping
    """
    print("[dense] Loading prepared corpus...")
    doc_ids, dense_texts = load_dense_corpus(prepared_path)

    print(f"[dense] Loaded docs: {len(doc_ids)}")
    if not doc_ids:
        raise ValueError("No documents found in prepared corpus.")

    print("[dense] Loading sentence-transformer model...")
    model = load_dense_model(model_name)

    print("[dense] Encoding corpus...")
    embeddings = model.encode(
        dense_texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    print("[dense] Building FAISS index...")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    os.makedirs(os.path.dirname(index_path), exist_ok=True)

    print(f"[dense] Saving FAISS index to: {index_path}")
    faiss.write_index(index, index_path)

    print(f"[dense] Saving doc_id mapping to: {doc_ids_path}")
    with open(doc_ids_path, "wb") as f:
        pickle.dump(doc_ids, f)

    print("[dense] Done.")
    print(f"[dense] Total vectors in index: {index.ntotal}")


def load_dense_index(index_path: str, doc_ids_path: str):
    """
    Load FAISS index + position->doc_id mapping.
    """
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"Dense index not found: {index_path}")

    if not os.path.exists(doc_ids_path):
        raise FileNotFoundError(f"Dense doc_ids mapping not found: {doc_ids_path}")

    index = faiss.read_index(index_path)

    with open(doc_ids_path, "rb") as f:
        doc_ids = pickle.load(f)

    return index, doc_ids


def build_doc_lookup(prepared_path: str):
    """
    Build lookup dict so retrieval results can return title/snippet.
    """
    doc_lookup = {}

    with open(prepared_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            doc_lookup[d["doc_id"]] = {
                "title": d.get("title", ""),
                "snippet": d.get("raw_text", "")
            }

    return doc_lookup


class DenseRetriever:
    """Loads the model, FAISS index, and doc lookup once for reuse across queries."""

    def __init__(
        self,
        index_path: str,
        doc_ids_path: str,
        prepared_path: str,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        print("[dense] Loading index...")
        self.index, self.doc_ids = load_dense_index(index_path, doc_ids_path)
        print("[dense] Loading model...")
        self.model = load_dense_model(model_name)
        self.doc_lookup = build_doc_lookup(prepared_path)

    def retrieve(self, query: str, k: int = 20) -> List[Dict]:
        q_emb = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        q_emb = np.asarray(q_emb, dtype=np.float32)
        scores, idxs = self.index.search(q_emb, k)

        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            doc_id = self.doc_ids[idx]
            meta = self.doc_lookup.get(doc_id, {})
            results.append({
                "doc_id": doc_id,
                "score": float(score),
                "title": meta.get("title", ""),
                "snippet": meta.get("snippet", "")[:300],
            })
        return results


def dense_retrieve(
    query: str,
    index_path: str,
    doc_ids_path: str,
    prepared_path: str,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    k: int = 20
) -> List[Dict]:
    """Single-call dense retrieval. Use DenseRetriever for repeated queries."""
    retriever = DenseRetriever(index_path, doc_ids_path, prepared_path, model_name)
    return retriever.retrieve(query, k)
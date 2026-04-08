import json
import os
import sys
from typing import Dict, List

from sentence_transformers import CrossEncoder

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_device

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_reranker(model_name: str = RERANKER_MODEL_NAME) -> CrossEncoder:
    """Load and return the cross-encoder reranking model."""
    return CrossEncoder(model_name, device=get_device())


def load_doc_text_lookup(prepared_path: str) -> Dict[str, str]:
    """
    Build a doc_id -> raw_text mapping from the preprocessed corpus.

    Parameters
    ----------
    prepared_path : str
        Path to corpus_preprocessed.jsonl.

    Returns
    -------
    dict mapping str(doc_id) -> raw_text
    """
    lookup: Dict[str, str] = {}
    with open(prepared_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            lookup[str(d["doc_id"])] = d["raw_text"]
    return lookup


def rerank(
    query: str,
    hybrid_results: List[Dict],
    doc_text_lookup: Dict[str, str],
    reranker: CrossEncoder,
    top_n: int = 20,
) -> List[Dict]:
    """
    Rerank the top-N hybrid retrieval results using a cross-encoder.

    Parameters
    ----------
    query : str
        Input query / claim.
    hybrid_results : list of dicts
        Output of the hybrid pipeline, each with keys:
        doc_id, score (hybrid), bm25_score, dense_score.
    doc_text_lookup : dict
        Maps str(doc_id) -> raw_text for cross-encoder input.
    reranker : CrossEncoder
        Loaded cross-encoder model.
    top_n : int
        Number of top hybrid candidates to rerank.

    Returns
    -------
    list of dicts, each with keys:
        doc_id, cross_score, score (hybrid), bm25_score, dense_score
        sorted by cross_score descending.
    """
    candidates = hybrid_results[:top_n]

    pairs = []
    metadata = []
    for row in candidates:
        doc_id = str(row["doc_id"])
        doc_text = doc_text_lookup.get(doc_id, "")
        pairs.append((query, doc_text))
        metadata.append(row)

    cross_scores = reranker.predict(pairs)

    reranked: List[Dict] = []
    for row, cross_score in zip(metadata, cross_scores):
        reranked.append(
            {
                "doc_id": row["doc_id"],
                "cross_score": float(cross_score),
                "score": row["score"],
                "bm25_score": row["bm25_score"],
                "dense_score": row["dense_score"],
            }
        )

    reranked.sort(key=lambda x: x["cross_score"], reverse=True)
    return reranked

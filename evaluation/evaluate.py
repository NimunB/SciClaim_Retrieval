

# Did we retrieve the right documents for a given query (top 20)
import csv
import math
import os
from typing import Dict, Iterable, List, Optional, Sequence, Set

from config import SCIFACT_DIR


def _load_qrels_for_query(query_id: str, split: str = "train") -> Set[str]:
    """
    Load relevant corpus IDs for one query ID from SciFact qrels.
    """
    qrels_path = os.path.join(SCIFACT_DIR, "qrels", f"{split}.tsv")
    if not os.path.exists(qrels_path):
        raise FileNotFoundError(f"Qrels file not found: {qrels_path}")

    relevant_doc_ids: Set[str] = set()
    with open(qrels_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row["query-id"] == str(query_id) and float(row["score"]) > 0:
                relevant_doc_ids.add(str(row["corpus-id"]))

    return relevant_doc_ids


def _recall_at_k(ranked_doc_ids: Sequence[str], relevant_doc_ids: Set[str], k: int) -> float:
    if not relevant_doc_ids:
        return 0.0
    top_k = set(ranked_doc_ids[:k])
    return len(top_k.intersection(relevant_doc_ids)) / len(relevant_doc_ids)


def _dcg_at_k(ranked_doc_ids: Sequence[str], relevant_doc_ids: Set[str], k: int) -> float:
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        rel = 1.0 if doc_id in relevant_doc_ids else 0.0
        if rel > 0:
            dcg += rel / math.log2(rank + 1)
    return dcg


def _idcg_at_k(num_relevant: int, k: int) -> float:
    ideal_hits = min(num_relevant, k)
    idcg = 0.0
    for rank in range(1, ideal_hits + 1):
        idcg += 1.0 / math.log2(rank + 1)
    return idcg


def _ndcg_at_k(ranked_doc_ids: Sequence[str], relevant_doc_ids: Set[str], k: int) -> float:
    if not relevant_doc_ids:
        return 0.0
    dcg = _dcg_at_k(ranked_doc_ids, relevant_doc_ids, k)
    idcg = _idcg_at_k(len(relevant_doc_ids), k)
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_retrieval_results(
    results: Iterable[Dict],
    query_id: Optional[str] = None,
    split: str = "test",
    pipelineStage: str = "retrieval",
    k_values: Optional[Sequence[int]] = None,
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Evaluate ranked retrieval results for exactly one SciFact query.

    Args:
        results: Ranked list of retrieval outputs. Each item must include "doc_id".
        query_id: SciFact query ID to evaluate against. If None, reads
            SCIFACT_EVAL_QUERY_ID from environment or defaults to "4".
        split: Which qrels split to use ("train" or "test").
        pipelineStage: Evaluation stage selector.
            - "retrieval": use k in (1, 3, 5), matching top-20 retrieval output.
            - "reranking": use k in (1, 2, 3), matching top-3 reranking output.
        k_values: Optional explicit cutoffs for Recall@k and nDCG@k.
            If provided, these override pipelineStage defaults.

    Returns:
        Dict containing Recall@k and nDCG@k metrics.
    """
    # Stage-aware defaults ensure we evaluate each pipeline at realistic cutoffs.
    if k_values is None:
        if pipelineStage == "retrieval":
            k_values = (1, 3, 5)
        elif pipelineStage == "reranking":
            k_values = (1, 2, 3)
        else:
            raise ValueError(
                "pipelineStage must be either 'retrieval' or 'reranking'"
            )

    resolved_query_id = str(query_id or os.getenv("SCIFACT_EVAL_QUERY_ID", "4"))
    ranked_doc_ids: List[str] = [str(r["doc_id"]) for r in results if "doc_id" in r]

    relevant_doc_ids = _load_qrels_for_query(resolved_query_id, split=split)
    if not relevant_doc_ids:
        if verbose:
            print(
                f"\n[WARN] No relevant documents found for query_id={resolved_query_id} in split='{split}'."
            )
            print("Recall@k and nDCG@k will be reported as 0.0.")
        metrics: Dict[str, float] = {}
        for k in k_values:
            metrics[f"Recall@{k}"] = 0.0
            metrics[f"nDCG@{k}"] = 0.0
            if verbose:
                print(f"Recall@{k}: 0.0000")
                print(f"nDCG@{k}:   0.0000")
        return metrics

    metrics: Dict[str, float] = {}
    if verbose:
        print(f"\nEvaluation for query_id={resolved_query_id} ({split} split)")
        print(f"Relevant docs in qrels: {len(relevant_doc_ids)}")
        print(f"Retrieved docs provided: {len(ranked_doc_ids)}")

    for k in k_values:
        recall_k = _recall_at_k(ranked_doc_ids, relevant_doc_ids, k)
        ndcg_k = _ndcg_at_k(ranked_doc_ids, relevant_doc_ids, k)
        metrics[f"Recall@{k}"] = recall_k
        metrics[f"nDCG@{k}"] = ndcg_k
        if verbose:
            print(f"Recall@{k}: {recall_k:.4f}")
            print(f"nDCG@{k}:   {ndcg_k:.4f}")

    return metrics


def evaluate_verdict_accuracy(
    predictions: List[Dict],
    gold_verdicts: Dict[str, str],
) -> Dict:
    """Compare predicted verdicts against gold labels and return accuracy metrics.

    Args:
        predictions: List of dicts with "query_id" and "predicted_verdict" keys.
        gold_verdicts: Dict mapping query_id to gold label (SUPPORTS/REFUTES/NOT_ENOUGH_INFO).

    Returns:
        Dict with overall accuracy, per-class accuracy, and raw counts.
    """
    classes = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
    class_correct = {c: 0 for c in classes}
    class_total = {c: 0 for c in classes}
    overall_correct = 0
    evaluated = 0

    for pred in predictions:
        qid = str(pred["query_id"])
        predicted = pred["predicted_verdict"]
        gold = gold_verdicts.get(qid)
        if gold is None:
            continue
        evaluated += 1
        class_total[gold] = class_total.get(gold, 0) + 1
        if predicted == gold:
            overall_correct += 1
            class_correct[gold] = class_correct.get(gold, 0) + 1

    overall_accuracy = overall_correct / evaluated if evaluated > 0 else 0.0
    per_class_accuracy = {
        c: (class_correct[c] / class_total[c] if class_total[c] > 0 else 0.0)
        for c in classes
    }

    return {
        "accuracy": overall_accuracy,
        "correct": overall_correct,
        "evaluated": evaluated,
        "per_class_accuracy": per_class_accuracy,
        "per_class_counts": {
            c: {"correct": class_correct[c], "total": class_total[c]} for c in classes
        },
    }
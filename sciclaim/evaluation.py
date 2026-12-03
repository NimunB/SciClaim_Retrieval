import math

# Cutoffs reported for every ranking; nDCG@10 is the standard BEIR headline metric
DEFAULT_K_VALUES = (1, 3, 5, 10, 20)


# Fraction of the relevant documents that appear in the top k
def recall_at_k(ranked_doc_ids: list, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked_doc_ids[:k]) & relevant) / len(relevant)


# Discounted gain of the ranking, divided by the gain of a perfect ranking
def ndcg_at_k(ranked_doc_ids: list, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    # Binary relevance: a hit at rank r contributes 1 / log2(r + 1)
    dcg = sum(1.0 / math.log2(rank + 1) for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1) if doc_id in relevant)
    # The ideal ranking puts every relevant document first
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / idcg


# One over the rank of the first relevant document, or zero if none was retrieved
def reciprocal_rank(ranked_doc_ids: list, relevant: set) -> float:
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


# All ranking metrics for a single query
def evaluate_ranking(ranked_doc_ids: list, relevant: set, k_values=DEFAULT_K_VALUES) -> dict:
    ranked_doc_ids = [str(d) for d in ranked_doc_ids]
    metrics = {}
    for k in k_values:
        metrics[f"Recall@{k}"] = recall_at_k(ranked_doc_ids, relevant, k)
        metrics[f"nDCG@{k}"] = ndcg_at_k(ranked_doc_ids, relevant, k)
    metrics["MRR"] = reciprocal_rank(ranked_doc_ids, relevant)
    return metrics


# Average each metric over queries, giving every query equal weight
def macro_average(per_query_metrics: list) -> dict:
    if not per_query_metrics:
        return {}
    return {name: sum(m[name] for m in per_query_metrics) / len(per_query_metrics) for name in per_query_metrics[0]}


# Compare predicted verdicts with gold labels, overall and per class
def evaluate_verdict_accuracy(predictions: list, gold_verdicts: dict) -> dict:
    classes = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
    correct = {c: 0 for c in classes}
    total = {c: 0 for c in classes}
    for pred in predictions:
        gold = gold_verdicts.get(str(pred["query_id"]))
        # Skip claims that have no gold label
        if gold is None:
            continue
        total[gold] += 1
        if pred["predicted_verdict"] == gold:
            correct[gold] += 1
    evaluated = sum(total.values())
    return {
        "accuracy": sum(correct.values()) / evaluated if evaluated else 0.0,
        "correct": sum(correct.values()),
        "evaluated": evaluated,
        "per_class_accuracy": {c: (correct[c] / total[c] if total[c] else 0.0) for c in classes},
        "per_class_counts": {c: {"correct": correct[c], "total": total[c]} for c in classes},
    }

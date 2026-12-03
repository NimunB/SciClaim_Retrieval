import math
import random

# Cutoffs reported for every ranking; nDCG@10 is the standard BEIR headline metric
DEFAULT_K_VALUES = (1, 3, 5, 10, 20)


# Fraction of the relevant documents that appear in the top k
def recall_at_k(ranked_doc_ids: list, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked_doc_ids[:k]) & relevant) / len(relevant)


# Fraction of the top k results that are relevant
def precision_at_k(ranked_doc_ids: list, relevant: set, k: int) -> float:
    return len(set(ranked_doc_ids[:k]) & relevant) / k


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


# Mean of the precision values at each rank where a relevant document appears
def average_precision(ranked_doc_ids: list, relevant: set) -> float:
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


# All ranking metrics for a single query
def evaluate_ranking(ranked_doc_ids: list, relevant: set, k_values=DEFAULT_K_VALUES) -> dict:
    ranked_doc_ids = [str(d) for d in ranked_doc_ids]
    metrics = {}
    for k in k_values:
        metrics[f"Recall@{k}"] = recall_at_k(ranked_doc_ids, relevant, k)
        metrics[f"nDCG@{k}"] = ndcg_at_k(ranked_doc_ids, relevant, k)
        metrics[f"Precision@{k}"] = precision_at_k(ranked_doc_ids, relevant, k)
    metrics["MRR"] = reciprocal_rank(ranked_doc_ids, relevant)
    metrics["MAP"] = average_precision(ranked_doc_ids, relevant)
    return metrics


# Score every query with pytrec_eval, the standard TREC evaluation tool
def trec_metrics(rankings: dict, qrels: dict, k_values=DEFAULT_K_VALUES) -> dict:
    import pytrec_eval

    cutoffs = ",".join(str(k) for k in k_values)
    evaluator = pytrec_eval.RelevanceEvaluator(
        {qid: {doc_id: 1 for doc_id in rel} for qid, rel in qrels.items() if qid in rankings},
        {f"ndcg_cut.{cutoffs}", f"recall.{cutoffs}", f"P.{cutoffs}", "recip_rank", "map"},
    )
    # trec_eval re-sorts by score, so pass scores that encode our exact rank order
    run = {qid: {doc_id: float(len(docs) - i) for i, doc_id in enumerate(docs)} for qid, docs in rankings.items()}
    raw = evaluator.evaluate(run)
    per_query = {}
    for qid, m in raw.items():
        row = {}
        for k in k_values:
            row[f"Recall@{k}"] = m[f"recall_{k}"]
            row[f"nDCG@{k}"] = m[f"ndcg_cut_{k}"]
            row[f"Precision@{k}"] = m[f"P_{k}"]
        row["MRR"] = m["recip_rank"]
        row["MAP"] = m["map"]
        per_query[qid] = row
    return per_query


# Score every query, preferring pytrec_eval and falling back to the built-in functions
def score_rankings(rankings: dict, qrels: dict, k_values=DEFAULT_K_VALUES) -> tuple:
    try:
        return trec_metrics(rankings, qrels, k_values), "pytrec_eval"
    except ImportError:
        builtin = {qid: evaluate_ranking(docs, qrels[qid], k_values) for qid, docs in rankings.items()}
        return builtin, "builtin"


# 95% confidence interval of a mean, by resampling the queries with replacement
def bootstrap_ci(values: list, n_resamples: int = 1000, seed: int = 0) -> tuple:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return (means[int(0.025 * n_resamples)], means[int(0.975 * n_resamples) - 1])


# Two-sided p-value for "these two systems are equally good", from paired per-query scores
def paired_randomization_test(a: list, b: list, n_permutations: int = 10000, seed: int = 0) -> float:
    diffs = [x - y for x, y in zip(a, b)]
    observed = abs(sum(diffs))
    if observed == 0:
        return 1.0
    rng = random.Random(seed)
    # If the systems were equal, each per-query difference could have had either sign
    extreme = sum(1 for _ in range(n_permutations) if abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed)
    return (extreme + 1) / (n_permutations + 1)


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
    # Rows are the true label, columns are what the model answered (UNKNOWN = unparseable)
    confusion = {c: {p: 0 for p in classes + ["UNKNOWN"]} for c in classes}
    for pred in predictions:
        gold = gold_verdicts.get(str(pred["query_id"]))
        if gold is not None:
            answered = pred["predicted_verdict"] if pred["predicted_verdict"] in classes else "UNKNOWN"
            confusion[gold][answered] += 1
    return {
        "confusion": confusion,
        "accuracy": sum(correct.values()) / evaluated if evaluated else 0.0,
        "correct": sum(correct.values()),
        "evaluated": evaluated,
        "per_class_accuracy": {c: (correct[c] / total[c] if total[c] else 0.0) for c in classes},
        "per_class_counts": {c: {"correct": correct[c], "total": total[c]} for c in classes},
    }

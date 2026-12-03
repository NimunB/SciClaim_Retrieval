import math

import pytest

from sciclaim.evaluation import (
    average_precision,
    bootstrap_ci,
    evaluate_ranking,
    evaluate_verdict_accuracy,
    macro_average,
    ndcg_at_k,
    paired_randomization_test,
    recall_at_k,
    reciprocal_rank,
)


# A perfect ranking scores 1 on every metric
def test_perfect_ranking():
    m = evaluate_ranking(["a", "b", "c"], {"a", "b"}, k_values=(1, 3))
    assert m["nDCG@3"] == pytest.approx(1.0)
    assert m["Recall@3"] == 1.0
    assert m["MRR"] == 1.0
    assert m["MAP"] == pytest.approx(1.0)


# One relevant document at rank 2: checked against values worked out by hand
def test_single_hit_at_rank_two():
    ranked, relevant = ["x", "a", "y"], {"a"}
    assert recall_at_k(ranked, relevant, 1) == 0.0
    assert recall_at_k(ranked, relevant, 3) == 1.0
    assert ndcg_at_k(ranked, relevant, 3) == pytest.approx(1 / math.log2(3))
    assert reciprocal_rank(ranked, relevant) == 0.5
    assert average_precision(ranked, relevant) == 0.5


# Nothing relevant retrieved scores zero everywhere
def test_no_hits():
    m = evaluate_ranking(["x", "y"], {"a"}, k_values=(1,))
    assert m == {"Recall@1": 0.0, "nDCG@1": 0.0, "Precision@1": 0.0, "MRR": 0.0, "MAP": 0.0}


def test_macro_average():
    assert macro_average([{"m": 1.0}, {"m": 0.0}]) == {"m": 0.5}
    assert macro_average([]) == {}


# The built-in metrics must agree with the standard TREC tool
def test_matches_pytrec_eval():
    pytest.importorskip("pytrec_eval")
    from sciclaim.evaluation import trec_metrics

    rankings = {"1": ["a", "x", "b", "y"], "2": ["x", "y", "c"], "3": ["x", "y"]}
    qrels = {"1": {"a", "b"}, "2": {"c"}, "3": {"z"}}
    official = trec_metrics(rankings, qrels, k_values=(1, 3))
    for qid, ranked in rankings.items():
        ours = evaluate_ranking(ranked, qrels[qid], k_values=(1, 3))
        for name, value in ours.items():
            assert official[qid][name] == pytest.approx(value, abs=1e-4), (qid, name)


# The interval must contain the mean and be repeatable
def test_bootstrap_ci():
    values = [0.0, 1.0] * 50
    low, high = bootstrap_ci(values)
    assert low < 0.5 < high
    assert bootstrap_ci(values) == (low, high)


# Identical systems are not significantly different; a consistently better one is
def test_randomization_test():
    a = [0.5] * 40
    assert paired_randomization_test(a, a) == 1.0
    assert paired_randomization_test(a, [0.9] * 40) < 0.01


def test_verdict_accuracy():
    preds = [
        {"query_id": "1", "predicted_verdict": "SUPPORTS"},
        {"query_id": "2", "predicted_verdict": "SUPPORTS"},
        {"query_id": "3", "predicted_verdict": "UNKNOWN"},
    ]
    gold = {"1": "SUPPORTS", "2": "REFUTES", "3": "NOT_ENOUGH_INFO"}
    acc = evaluate_verdict_accuracy(preds, gold)
    assert acc["accuracy"] == pytest.approx(1 / 3)
    assert acc["per_class_counts"]["SUPPORTS"] == {"correct": 1, "total": 1}
    assert acc["per_class_accuracy"]["REFUTES"] == 0.0
    # The confusion table has one row per true label and counts unparseable answers separately
    assert acc["confusion"]["REFUTES"]["SUPPORTS"] == 1
    assert acc["confusion"]["NOT_ENOUGH_INFO"]["UNKNOWN"] == 1
    assert sum(sum(row.values()) for row in acc["confusion"].values()) == 3


# Precision counts relevant results among the top k, even when fewer than k were returned
def test_precision_at_k():
    from sciclaim.evaluation import precision_at_k

    assert precision_at_k(["a", "x", "b"], {"a", "b"}, 3) == pytest.approx(2 / 3)
    assert precision_at_k(["a"], {"a"}, 5) == pytest.approx(1 / 5)

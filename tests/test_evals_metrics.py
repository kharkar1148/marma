from evals.metrics import (
    extraction_scores,
    forbidden_rate,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k_counts_relevant_items() -> None:
    assert recall_at_k(["a", "b", "c"], ["a", "c"], 3) == 1.0
    assert recall_at_k(["b", "c"], ["a", "c"], 2) == 0.5


def test_recall_at_k_with_no_relevant_items_is_one() -> None:
    assert recall_at_k([], [], 5) == 1.0


def test_precision_at_k_uses_the_retrieved_window() -> None:
    assert precision_at_k(["a", "b"], ["a"], 2) == 0.5
    assert precision_at_k([], ["a"], 2) == 0.0
    assert precision_at_k([], [], 2) == 1.0


def test_reciprocal_rank_uses_first_relevant_position() -> None:
    assert reciprocal_rank(["x", "a", "b"], ["a", "b"]) == 0.5
    assert reciprocal_rank(["x"], ["a"]) == 0.0


def test_ndcg_at_k_rewards_relevant_items_near_the_top() -> None:
    assert ndcg_at_k(["a", "b"], ["a", "b"], 2) == 1.0
    assert ndcg_at_k(["x", "a"], ["a"], 2) < 1.0


def test_forbidden_rate() -> None:
    assert forbidden_rate(["a", "b"], ["b"], 2) == 1.0
    assert forbidden_rate(["a", "b"], ["c"], 2) == 0.0
    assert forbidden_rate(["a"], [], 1) == 0.0


def test_extraction_scores_match_pairs() -> None:
    expected = [("deploy fails on staging", "run migrations before deploy")]
    actual = [("staging deploy fails", "run migrations before deploying")]
    metrics, unmatched_expected, unmatched_actual = extraction_scores(expected, actual)
    assert metrics["f1"] == 1.0
    assert unmatched_expected == []
    assert unmatched_actual == []


def test_extraction_scores_report_missing_and_extra_pairs() -> None:
    expected = [("refund approval", "ask a manager")]
    actual = [("office coffee", "order whole beans")]
    metrics, unmatched_expected, unmatched_actual = extraction_scores(expected, actual)
    assert metrics["recall"] == 0.0
    assert metrics["precision"] == 0.0
    assert unmatched_expected == [0]
    assert unmatched_actual == [0]

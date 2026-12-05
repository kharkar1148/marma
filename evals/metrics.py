"""Metric implementations for the evaluation harness."""

import math
import re
from collections.abc import Sequence

_TOKEN_PATTERN = re.compile(r"\w+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_PATTERN.findall(text.casefold()))


def token_jaccard(first: str, second: str) -> float:
    left = _tokens(first)
    right = _tokens(second)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def match_text(actual: str, expected: str, threshold: float = 0.5) -> bool:
    return token_jaccard(actual, expected) >= threshold


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    if not relevant:
        return 1.0
    found = set(retrieved[:k]) & set(relevant)
    return len(found) / len(relevant)


def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    if not retrieved or k <= 0:
        return 1.0 if not relevant else 0.0
    window = retrieved[:k]
    if not window:
        return 1.0 if not relevant else 0.0
    return len(set(window) & set(relevant)) / len(window)


def reciprocal_rank(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    relevant_set = set(relevant)
    for index, item in enumerate(retrieved, start=1):
        if item in relevant_set:
            return 1.0 / index
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    if not relevant:
        return 1.0
    relevant_set = set(relevant)
    dcg = 0.0
    for index, item in enumerate(retrieved[:k], start=1):
        if item in relevant_set:
            dcg += 1.0 / math.log2(index + 1)
    ideal = sum(1.0 / math.log2(index + 1) for index in range(1, min(len(relevant_set), k) + 1))
    return dcg / ideal if ideal else 0.0


def forbidden_rate(retrieved: Sequence[str], forbidden: Sequence[str], k: int) -> float:
    if not forbidden:
        return 0.0
    return 1.0 if set(retrieved[:k]) & set(forbidden) else 0.0


def extraction_scores(
    expected: Sequence[tuple[str, str]],
    actual: Sequence[tuple[str, str]],
    *,
    threshold: float = 0.5,
) -> tuple[dict[str, float], list[int], list[int]]:
    """Greedily match expected ``(trigger, lesson)`` pairs to actual pairs.

    Returns ``(metrics, unmatched_expected_indices, unmatched_actual_indices)``.
    """

    used_actual: set[int] = set()
    unmatched_expected: list[int] = []
    matched_actual: set[int] = set()

    for expected_index, (expected_trigger, expected_lesson) in enumerate(expected):
        best_index = -1
        best_score = threshold
        for actual_index, (actual_trigger, actual_lesson) in enumerate(actual):
            if actual_index in used_actual:
                continue
            trigger_score = token_jaccard(actual_trigger, expected_trigger)
            lesson_score = token_jaccard(actual_lesson, expected_lesson)
            score = (trigger_score + lesson_score) / 2.0
            if score >= best_score:
                best_score = score
                best_index = actual_index
        if best_index < 0:
            unmatched_expected.append(expected_index)
        else:
            used_actual.add(best_index)
            matched_actual.add(best_index)

    unmatched_actual = [index for index in range(len(actual)) if index not in matched_actual]
    precision = len(matched_actual) / len(actual) if actual else 1.0 if not expected else 0.0
    recall = (len(expected) - len(unmatched_expected)) / len(expected) if expected else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return (
        {"precision": precision, "recall": recall, "f1": f1},
        unmatched_expected,
        unmatched_actual,
    )

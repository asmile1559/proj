from __future__ import annotations

import math
from collections import Counter
from difflib import SequenceMatcher


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def cosine_similarity(left: list[float], right: list[float]) -> float:
    _ensure_equal_length(left, right)
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    dot = sum(x * y for x, y in zip(left, right, strict=True))
    return dot / (left_norm * right_norm)


def l2_distance(left: list[float], right: list[float]) -> float:
    _ensure_equal_length(left, right)
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(left, right, strict=True)))


def mean_absolute_difference(left: list[float], right: list[float]) -> float:
    _ensure_equal_length(left, right)
    return mean([abs(x - y) for x, y in zip(left, right, strict=True)])


def symmetric_kl_divergence(left: list[float], right: list[float]) -> float:
    _ensure_equal_length(left, right)
    left_prob = _softmax(left)
    right_prob = _softmax(right)
    return (_kl_divergence(left_prob, right_prob) + _kl_divergence(right_prob, left_prob)) / 2.0


def text_similarity(left: str, right: str) -> float:
    if not left and not right:
        return 1.0
    ratio = SequenceMatcher(None, left, right).ratio()
    jaccard = _token_jaccard(left, right)
    return (ratio + jaccard) / 2.0


def _softmax(values: list[float]) -> list[float]:
    if not values:
        return []
    max_value = max(values)
    exps = [math.exp(value - max_value) for value in values]
    total = sum(exps)
    if total == 0.0:
        return [0.0 for _ in values]
    return [value / total for value in exps]


def _kl_divergence(left: list[float], right: list[float]) -> float:
    epsilon = 1e-9
    return sum(p * math.log((p + epsilon) / (q + epsilon)) for p, q in zip(left, right, strict=True))


def _token_jaccard(left: str, right: str) -> float:
    left_tokens = Counter(left.lower().split())
    right_tokens = Counter(right.lower().split())
    if not left_tokens and not right_tokens:
        return 1.0
    intersection = sum((left_tokens & right_tokens).values())
    union = sum((left_tokens | right_tokens).values())
    if union == 0:
        return 0.0
    return intersection / union


def _ensure_equal_length(left: list[float], right: list[float]) -> None:
    if len(left) != len(right):
        raise ValueError("Metric inputs must have the same length")

"""Independently testable ranking and catalog metric functions."""

from math import log2


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _validate_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be positive")


def precision_at_k(recommendations: list[str], relevant: set[str], k: int) -> float:
    _validate_k(k)
    top = _unique(recommendations)[:k]
    return 0.0 if not top else len(set(top) & relevant) / k


def recall_at_k(recommendations: list[str], relevant: set[str], k: int) -> float:
    _validate_k(k)
    return (
        0.0 if not relevant else len(set(_unique(recommendations)[:k]) & relevant) / len(relevant)
    )


def ndcg_at_k(recommendations: list[str], relevant: set[str], k: int) -> float:
    _validate_k(k)
    if not relevant:
        return 0.0
    dcg = sum(
        1 / log2(index + 2)
        for index, item in enumerate(_unique(recommendations)[:k])
        if item in relevant
    )
    ideal = sum(1 / log2(index + 2) for index in range(min(k, len(relevant))))
    return dcg / ideal


def hit_rate_at_k(recommendations: list[str], relevant: set[str], k: int) -> float:
    _validate_k(k)
    return float(bool(set(_unique(recommendations)[:k]) & relevant))


def reciprocal_rank(recommendations: list[str], relevant: set[str]) -> float:
    for index, item in enumerate(_unique(recommendations), start=1):
        if item in relevant:
            return 1 / index
    return 0.0


def catalog_coverage(recommendation_lists: list[list[str]], eligible_catalog: set[str]) -> float:
    return (
        0.0
        if not eligible_catalog
        else len(set().union(*map(set, recommendation_lists)) & eligible_catalog)
        / len(eligible_catalog)
    )


def user_coverage(recommendation_lists: list[list[str]], k: int) -> float:
    _validate_k(k)
    return (
        0.0
        if not recommendation_lists
        else sum(len(_unique(items)) >= k for items in recommendation_lists)
        / len(recommendation_lists)
    )


def average_recommendation_popularity(
    recommendation_lists: list[list[str]], popularity: dict[str, float]
) -> float:
    values = [
        popularity.get(item, 0.0) for items in recommendation_lists for item in _unique(items)
    ]
    return sum(values) / len(values) if values else 0.0


def novelty(
    recommendation_lists: list[list[str]], popularity: dict[str, float], interaction_count: int
) -> float:
    if interaction_count <= 0:
        return 0.0
    values = [
        -log2(max(popularity.get(item, 0.0), 1.0) / interaction_count)
        for items in recommendation_lists
        for item in _unique(items)
    ]
    return sum(values) / len(values) if values else 0.0


def category_diversity(
    recommendations: list[str], categories: dict[str, str | None]
) -> float | None:
    values = [categories.get(item) for item in _unique(recommendations)]
    if len(values) < 2 or any(value is None for value in values):
        return None
    pairs = len(values) * (len(values) - 1) / 2
    different = sum(
        values[left] != values[right]
        for left in range(len(values))
        for right in range(left + 1, len(values))
    )
    return different / pairs

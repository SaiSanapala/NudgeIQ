"""Deterministic numeric PSI and categorical Jensen-Shannon drift."""

from collections import Counter
from collections.abc import Sequence

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance


def population_stability_index(
    reference: Sequence[float], current: Sequence[float], bins: int = 10
) -> float | None:
    if len(reference) < 2 or len(current) < 2:
        return None
    reference_array = np.asarray(reference, dtype=float)
    current_array = np.asarray(current, dtype=float)
    reference_array = reference_array[np.isfinite(reference_array)]
    current_array = current_array[np.isfinite(current_array)]
    if len(reference_array) < 2 or len(current_array) < 2:
        return None
    boundaries = np.unique(np.quantile(reference_array, np.linspace(0, 1, bins + 1)))
    if len(boundaries) < 2:
        return 0.0 if np.allclose(reference_array[0], current_array) else 1.0
    boundaries[0], boundaries[-1] = -np.inf, np.inf
    reference_counts = np.histogram(reference_array, boundaries)[0] / len(reference_array)
    current_counts = np.histogram(current_array, boundaries)[0] / len(current_array)
    epsilon = 1e-6
    reference_counts = np.clip(reference_counts, epsilon, None)
    current_counts = np.clip(current_counts, epsilon, None)
    return float(
        np.sum((current_counts - reference_counts) * np.log(current_counts / reference_counts))
    )


def numeric_wasserstein_distance(
    reference: Sequence[float], current: Sequence[float]
) -> float | None:
    """Return a finite, scale-aware supplemental statistic after removing non-finite values."""
    first = np.asarray(reference, dtype=float)
    second = np.asarray(current, dtype=float)
    first, second = first[np.isfinite(first)], second[np.isfinite(second)]
    if not len(first) or not len(second):
        return None
    return float(wasserstein_distance(first, second))


def missingness_change(
    reference: Sequence[object], current: Sequence[object]
) -> tuple[float | None, float | None, float | None, float | None]:
    """Return reference/current rates plus absolute and relative change."""
    if not reference or not current:
        return None, None, None, None
    first = sum(value is None for value in reference) / len(reference)
    second = sum(value is None for value in current) / len(current)
    absolute = second - first
    relative = absolute / first if first else (0.0 if second == 0 else None)
    return first, second, absolute, relative


def categorical_js_divergence(reference: Sequence[str], current: Sequence[str]) -> float | None:
    if not reference or not current:
        return None
    categories = sorted(set(reference) | set(current))
    reference_counts, current_counts = Counter(reference), Counter(current)
    first = np.asarray([reference_counts[item] for item in categories], dtype=float)
    second = np.asarray([current_counts[item] for item in categories], dtype=float)
    return float(jensenshannon(first / first.sum(), second / second.sum(), base=2) ** 2)


def unseen_category_rate(reference: Sequence[str], current: Sequence[str]) -> float | None:
    if not current:
        return None
    known = set(reference)
    return sum(item not in known for item in current) / len(current)


def drift_status(
    value: float | None,
    *,
    warning: float,
    critical: float,
    sample_size: int,
    minimum_sample_size: int,
) -> str:
    if value is None or sample_size < minimum_sample_size:
        return "insufficient_data"
    if value >= critical:
        return "critical"
    if value >= warning:
        return "warning"
    return "healthy"

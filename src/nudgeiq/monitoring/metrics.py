"""Small, independently testable operational metrics."""

from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np


def percentiles(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "p99": None}
    array = np.asarray(values, dtype=float)
    return {
        key: float(np.percentile(array, quantile))
        for key, quantile in (("p50", 50), ("p95", 95), ("p99", 99))
    }


def concentration(items: Iterable[str]) -> float:
    counts = Counter(items)
    total = sum(counts.values())
    return max(counts.values(), default=0) / total if total else 0.0


def duplicate_rate(groups: Sequence[Sequence[str]]) -> float:
    if not groups:
        return 0.0
    duplicates = sum(max(0, len(group) - len(set(group))) for group in groups)
    total = sum(len(group) for group in groups)
    return duplicates / total if total else 0.0


def long_tail_exposure(items: Sequence[str], bands: dict[str, str]) -> dict[str, float]:
    counts = Counter(bands.get(item, "unknown") for item in items)
    total = len(items)
    return {
        band: counts[band] / total if total else 0.0
        for band in ("head", "mid_tail", "long_tail", "unknown")
    }

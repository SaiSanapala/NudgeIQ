"""Shadow-output comparison; shadow failures never affect active output."""

from collections.abc import Sequence

import numpy as np
from scipy.stats import spearmanr


def top_k_overlap(active: Sequence[str], shadow: Sequence[str], k: int) -> float:
    first, second = set(active[:k]), set(shadow[:k])
    return len(first & second) / max(1, min(k, len(first), len(second)))


def rank_correlation(active: Sequence[str], shadow: Sequence[str]) -> float | None:
    common = sorted(set(active) & set(shadow))
    if len(common) < 2:
        return None
    active_ranks = [active.index(item) for item in common]
    shadow_ranks = [shadow.index(item) for item in common]
    result = spearmanr(active_ranks, shadow_ranks).statistic
    return None if np.isnan(result) else float(result)


def compare_outputs(active: Sequence[str], shadow: Sequence[str]) -> dict[str, float | int | None]:
    union = set(active) | set(shadow)
    return {
        "active_count": len(active),
        "shadow_count": len(shadow),
        "candidate_overlap": len(set(active) & set(shadow)) / len(union) if union else 1.0,
        "overlap_at_5": top_k_overlap(active, shadow, 5),
        "overlap_at_10": top_k_overlap(active, shadow, 10),
        "rank_correlation": rank_correlation(active, shadow),
        "active_only_items": len(set(active) - set(shadow)),
        "shadow_only_items": len(set(shadow) - set(active)),
    }

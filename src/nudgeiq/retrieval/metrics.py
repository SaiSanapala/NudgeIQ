"""Candidate-pool metrics, deliberately distinct from final ranking metrics."""

from statistics import median


def candidate_recall(candidates: set[str], relevant: set[str]) -> float:
    return len(candidates & relevant) / len(relevant) if relevant else 0.0


def candidate_hit_rate(candidates: set[str], relevant: set[str]) -> float:
    return float(bool(candidates & relevant)) if relevant else 0.0


def candidate_count_summary(counts: list[int], budget: int) -> dict[str, float]:
    if not counts:
        return {
            "average_candidate_count": 0.0,
            "median_candidate_count": 0.0,
            "full_budget_rate": 0.0,
        }
    return {
        "average_candidate_count": sum(counts) / len(counts),
        "median_candidate_count": float(median(counts)),
        "full_budget_rate": sum(count >= budget for count in counts) / len(counts),
    }

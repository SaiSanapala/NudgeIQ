"""User-randomized experiment metrics, uncertainty, SRM, and guardrails."""

from collections import Counter
from dataclasses import dataclass
from math import erf, sqrt
from statistics import mean
from typing import Any

import numpy as np
from scipy.stats import chi2


@dataclass(frozen=True)
class BinaryComparison:
    control_rate: float
    treatment_rate: float
    absolute_difference: float
    relative_lift: float | None
    standard_error: float
    confidence_interval: tuple[float, float]
    p_value: float
    control_users: int
    treatment_users: int


def binary_metric_comparison(
    control_successes: int,
    control_total: int,
    treatment_successes: int,
    treatment_total: int,
    confidence_level: float = 0.95,
) -> BinaryComparison:
    if min(control_total, treatment_total) <= 0:
        raise ValueError("both variants require assignment-unit observations")
    control = control_successes / control_total
    treatment = treatment_successes / treatment_total
    difference = treatment - control
    standard_error = sqrt(
        control * (1 - control) / control_total + treatment * (1 - treatment) / treatment_total
    )
    # 1.96 is exact enough for the required default; keep arbitrary confidence deterministic.
    from scipy.stats import norm

    critical = float(norm.ppf(0.5 + confidence_level / 2))
    z = difference / standard_error if standard_error else 0.0
    p_value = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2)))) if standard_error else 1.0
    return BinaryComparison(
        control,
        treatment,
        difference,
        difference / control if control else None,
        standard_error,
        (difference - critical * standard_error, difference + critical * standard_error),
        p_value,
        control_total,
        treatment_total,
    )


def bootstrap_mean_difference(
    control: list[float],
    treatment: list[float],
    *,
    samples: int = 2000,
    seed: int = 20260722,
    confidence_level: float = 0.95,
) -> dict[str, float]:
    if not control or not treatment:
        raise ValueError("both variants require assignment-unit observations")
    rng = np.random.default_rng(seed)
    values = np.empty(samples)
    for index in range(samples):
        values[index] = float(
            np.mean(rng.choice(treatment, len(treatment), replace=True))
            - np.mean(rng.choice(control, len(control), replace=True))
        )
    alpha = (1 - confidence_level) / 2
    return {
        "difference": mean(treatment) - mean(control),
        "ci_lower": float(np.quantile(values, alpha)),
        "ci_upper": float(np.quantile(values, 1 - alpha)),
        "samples": float(samples),
        "seed": float(seed),
    }


def sample_ratio_mismatch(
    observed: dict[str, int], allocations_basis_points: dict[str, int], minimum_sample: int = 50
) -> dict[str, Any]:
    total = sum(observed.values())
    expected = {
        variant: total * allocation / 10_000
        for variant, allocation in allocations_basis_points.items()
    }
    if total < minimum_sample or any(value <= 0 for value in expected.values()):
        return {
            "status": "insufficient_sample_size",
            "total_assignments": total,
            "observed": observed,
            "expected": expected,
            "test_statistic": None,
            "p_value": None,
        }
    statistic = sum(
        (observed.get(variant, 0) - expected_count) ** 2 / expected_count
        for variant, expected_count in expected.items()
    )
    p_value = float(chi2.sf(statistic, len(expected) - 1))
    return {
        "status": "warning" if p_value < 0.01 else "ok",
        "total_assignments": total,
        "observed": observed,
        "expected": expected,
        "deviation": {
            variant: observed.get(variant, 0) - value for variant, value in expected.items()
        },
        "test_statistic": statistic,
        "p_value": p_value,
    }


def evaluate_guardrails(
    metrics: dict[str, float], guardrails: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for name, rule in guardrails.items():
        value = metrics.get(name)
        operator = rule.get("operator", "max")
        threshold = float(rule["threshold"])
        violated = value is None or (value > threshold if operator == "max" else value < threshold)
        results[name] = {
            "value": value,
            "operator": operator,
            "threshold": threshold,
            "violated": violated,
            "critical": bool(rule.get("critical", False)),
        }
    return results


def conclusion_state(
    *,
    sample_size: int,
    primary_difference: float | None,
    primary_p_value: float | None,
    srm_status: str,
    guardrails: dict[str, dict[str, Any]],
    replay: bool = False,
) -> str:
    if replay:
        return "replay-only result"
    if srm_status == "warning":
        return "sample-ratio mismatch"
    if any(result["violated"] and result["critical"] for result in guardrails.values()):
        return "guardrail violation"
    if sample_size < 50 or primary_difference is None or primary_p_value is None:
        return "insufficient data"
    if primary_p_value >= 0.05:
        return "no detectable difference"
    return (
        "treatment improved primary metric"
        if primary_difference > 0
        else "treatment harmed primary metric"
    )


def user_level_variant_metrics(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Aggregate one record per assignment unit, never impressions as independent samples."""
    by_variant: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        users = by_variant.setdefault(str(row["variant_id"]), {})
        user = users.setdefault(
            str(row["user_id"]),
            {
                "exposed": False,
                "requests": 0,
                "impressions": 0,
                "click": False,
                "cart": False,
                "purchase": False,
                "revenue": 0.0,
                "promotion_offered": False,
                "promotion_redeemed": False,
            },
        )
        for flag in (
            "exposed",
            "click",
            "cart",
            "purchase",
            "promotion_offered",
            "promotion_redeemed",
        ):
            user[flag] = bool(user[flag] or row.get(flag, False))
        for count in ("requests", "impressions"):
            user[count] += int(row.get(count, 0))
        user["revenue"] += float(row.get("revenue", 0.0))
    output: dict[str, dict[str, float]] = {}
    for variant, users in by_variant.items():
        values = list(users.values())
        assigned = len(values)
        exposed = sum(item["exposed"] for item in values)
        output[variant] = {
            "assigned_users": float(assigned),
            "exposed_users": float(exposed),
            "requests": float(sum(item["requests"] for item in values)),
            "impressions": float(sum(item["impressions"] for item in values)),
            "click_through_rate": sum(item["click"] for item in values) / max(1, exposed),
            "add_to_cart_rate": sum(item["cart"] for item in values) / max(1, exposed),
            "conversion_rate": sum(item["purchase"] for item in values) / max(1, assigned),
            "promotion_offer_rate": sum(item["promotion_offered"] for item in values)
            / max(1, assigned),
            "promotion_redemption_rate": sum(item["promotion_redeemed"] for item in values)
            / max(1, sum(item["promotion_offered"] for item in values)),
            "revenue": sum(item["revenue"] for item in values),
            "revenue_per_assigned_user": sum(item["revenue"] for item in values) / max(1, assigned),
        }
    return output


def assignment_counts(assignments: list[str]) -> dict[str, int]:
    return dict(Counter(assignments))

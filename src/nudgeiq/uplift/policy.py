"""Profit-aware deterministic targeting policies and randomized-log evaluation."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from nudgeiq.uplift.schemas import PromotionConfiguration, UpliftRow


@dataclass(frozen=True)
class PolicyConfiguration:
    policy_type: str = "profit"
    profit_threshold: float = 0.0
    maximum_target_fraction: float = 1.0
    maximum_budget: float | None = None
    random_seed: int = 20260722


def incremental_profit_scores(
    rows: tuple[UpliftRow, ...],
    uplift: np.ndarray,
    treated_probability: np.ndarray,
    promotion: PromotionConfiguration,
) -> np.ndarray:
    order_values = np.asarray([row.expected_order_value for row in rows])
    revenue = uplift * order_values * promotion.gross_margin_rate
    cost = treated_probability * order_values * promotion.discount_percentage
    return revenue - cost


def select_policy(
    rows: tuple[UpliftRow, ...],
    uplift: np.ndarray,
    propensity: np.ndarray,
    profit: np.ndarray,
    config: PolicyConfiguration,
    expected_costs: np.ndarray | None = None,
) -> np.ndarray:
    count = len(rows)
    if config.policy_type == "none":
        return np.zeros(count, dtype=int)
    if config.policy_type == "all":
        return np.ones(count, dtype=int)
    if config.policy_type == "random":
        rng = np.random.default_rng(config.random_seed)
        selected = np.zeros(count, dtype=int)
        limit = int(np.floor(count * config.maximum_target_fraction))
        selected[rng.permutation(count)[:limit]] = 1
        return selected
    scores = {"propensity": propensity, "uplift": uplift, "profit": profit}.get(config.policy_type)
    if scores is None:
        raise ValueError(f"unknown policy type: {config.policy_type}")
    limit = int(np.floor(count * config.maximum_target_fraction))
    ordered = sorted(
        range(count), key=lambda index: (-float(scores[index]), rows[index].context_id)
    )
    selected = np.zeros(count, dtype=int)
    expected_cost = 0.0
    for index in ordered:
        if int(selected.sum()) >= limit:
            break
        if config.policy_type in {"uplift", "profit"} and scores[index] <= config.profit_threshold:
            continue
        cost = float(expected_costs[index]) if expected_costs is not None else 0.0
        if config.maximum_budget is not None and expected_cost + cost > config.maximum_budget:
            continue
        selected[index] = 1
        expected_cost += cost
    return selected


def evaluate_policy(
    rows: tuple[UpliftRow, ...], decisions: np.ndarray, gross_margin_rate: float = 0.35
) -> dict[str, Any]:
    if len(rows) != len(decisions):
        raise ValueError("policy decision count does not match contexts")
    values = []
    conversions = []
    revenues = []
    costs = []
    for row, decision in zip(rows, decisions, strict=True):
        probability = row.assignment_probability
        if decision:
            weight = row.treatment / probability
            values.append(weight * row.realized_profit)
            conversions.append(weight * row.observed_outcome)
            revenues.append(weight * row.realized_revenue)
            costs.append(weight * row.treatment_cost)
        else:
            weight = (1 - row.treatment) / (1 - probability)
            control_profit = row.realized_revenue * gross_margin_rate
            values.append(weight * control_profit)
            conversions.append(weight * row.observed_outcome)
            revenues.append(weight * row.realized_revenue)
            costs.append(0.0)
    return {
        "users": len(rows),
        "targeted_users": int(decisions.sum()),
        "targeting_rate": float(decisions.mean()) if len(decisions) else 0.0,
        "estimated_conversions_ipw": float(sum(conversions)),
        "estimated_revenue_ipw": float(sum(revenues)),
        "estimated_discount_cost_ipw": float(sum(costs)),
        "estimated_net_profit_ipw": float(sum(values)),
        "estimator": "inverse_propensity_weighted randomized-policy value",
    }

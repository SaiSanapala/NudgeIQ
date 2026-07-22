"""Observed-outcome uplift metrics for randomized treatment data."""

from typing import Any

import numpy as np

from nudgeiq.uplift.schemas import UpliftRow


def ipw_effect(rows: tuple[UpliftRow, ...]) -> np.ndarray:
    return np.asarray(
        [
            row.observed_outcome
            * (
                row.treatment / row.assignment_probability
                - (1 - row.treatment) / (1 - row.assignment_probability)
            )
            for row in rows
        ],
        dtype=float,
    )


def uplift_curve(rows: tuple[UpliftRow, ...], scores: np.ndarray) -> dict[str, list[float]]:
    if len(rows) != len(scores):
        raise ValueError("score count does not match uplift rows")
    order = sorted(
        range(len(rows)), key=lambda index: (-float(scores[index]), rows[index].context_id)
    )
    effects = ipw_effect(tuple(rows[index] for index in order))
    gains = np.concatenate(([0.0], np.cumsum(effects) / max(1, len(rows))))
    fractions = np.linspace(0.0, 1.0, len(rows) + 1)
    return {"fraction": fractions.tolist(), "gain": gains.tolist()}


def qini_coefficient(rows: tuple[UpliftRow, ...], scores: np.ndarray) -> float:
    curve = uplift_curve(rows, scores)
    fractions = np.asarray(curve["fraction"])
    gain = np.asarray(curve["gain"])
    random_gain = fractions * gain[-1]
    return float(np.trapezoid(gain - random_gain, fractions))


def uplift_at(rows: tuple[UpliftRow, ...], scores: np.ndarray, fraction: float) -> float:
    count = max(1, int(np.ceil(len(rows) * fraction)))
    order = sorted(
        range(len(rows)), key=lambda index: (-float(scores[index]), rows[index].context_id)
    )
    selected = tuple(rows[index] for index in order[:count])
    return float(np.mean(ipw_effect(selected))) if selected else 0.0


def decile_analysis(
    rows: tuple[UpliftRow, ...], scores: np.ndarray, truth: dict[str, float] | None = None
) -> list[dict[str, Any]]:
    order = sorted(
        range(len(rows)), key=lambda index: (-float(scores[index]), rows[index].context_id)
    )
    groups = np.array_split(order, min(10, len(rows))) if rows else []
    results = []
    for decile, indices in enumerate(groups, 1):
        segment = [rows[int(index)] for index in indices]
        treated = [row for row in segment if row.treatment]
        control = [row for row in segment if not row.treatment]
        treated_rate = (
            sum(row.observed_outcome for row in treated) / len(treated) if treated else 0.0
        )
        control_rate = (
            sum(row.observed_outcome for row in control) / len(control) if control else 0.0
        )
        observed = treated_rate - control_rate if treated and control else None
        se = (
            np.sqrt(
                treated_rate * (1 - treated_rate) / len(treated)
                + control_rate * (1 - control_rate) / len(control)
            )
            if treated and control
            else None
        )
        payload: dict[str, Any] = {
            "decile": decile,
            "users": len(segment),
            "treated_users": len(treated),
            "control_users": len(control),
            "treated_outcome_rate": treated_rate,
            "control_outcome_rate": control_rate,
            "observed_uplift": observed,
            "mean_estimated_uplift": float(np.mean([scores[int(index)] for index in indices])),
            "confidence_interval_95": (
                [observed - 1.96 * se, observed + 1.96 * se]
                if observed is not None and se is not None
                else None
            ),
            "incremental_conversions": (observed * len(segment) if observed is not None else None),
            "average_order_value": float(np.mean([row.expected_order_value for row in segment])),
            "promotion_cost": float(sum(row.treatment_cost for row in segment)),
            "net_value": float(sum(row.realized_profit for row in segment)),
        }
        if truth is not None:
            payload["mean_true_uplift_simulation_only"] = float(
                np.mean([truth[row.context_id] for row in segment])
            )
        results.append(payload)
    return results


def evaluate_uplift(
    rows: tuple[UpliftRow, ...], scores: np.ndarray, truth: dict[str, float] | None = None
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "qini_coefficient": qini_coefficient(rows, scores),
        "average_treatment_effect_ipw": float(np.mean(ipw_effect(rows))),
        "uplift_at_10pct": uplift_at(rows, scores, 0.10),
        "uplift_at_20pct": uplift_at(rows, scores, 0.20),
        "uplift_at_30pct": uplift_at(rows, scores, 0.30),
        "curve": uplift_curve(rows, scores),
        "deciles": decile_analysis(rows, scores, truth),
        "sample_size": len(rows),
    }
    if truth is not None:
        true = np.asarray([truth[row.context_id] for row in rows])
        report["pehe_simulation_only"] = float(np.sqrt(np.mean((scores - true) ** 2)))
        report["true_effect_correlation_simulation_only"] = (
            float(np.corrcoef(scores, true)[0, 1])
            if len(rows) > 1 and np.std(scores) and np.std(true)
            else 0.0
        )
    return report

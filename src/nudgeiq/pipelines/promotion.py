"""Explicit, environment-configured model promotion gates."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool | None
    candidate_value: float | None
    incumbent_value: float | None
    threshold: float | None
    reason: str


def evaluate_promotion_gates(
    model_type: str,
    candidate: dict[str, float],
    incumbent: dict[str, float],
    thresholds: dict[str, dict[str, Any]],
    *,
    artifact_valid: bool,
    test_split_used: bool = False,
    hidden_truth_contaminated: bool = False,
) -> tuple[str, list[GateResult]]:
    results: list[GateResult] = []
    if test_split_used:
        return "reject", [
            GateResult(
                "test_split_protection",
                False,
                None,
                None,
                None,
                "TEST cannot be used for routine promotion",
            )
        ]
    if hidden_truth_contaminated:
        return "reject", [
            GateResult(
                "hidden_truth_isolation",
                False,
                None,
                None,
                None,
                "hidden simulation truth contaminated model inputs",
            )
        ]
    results.append(
        GateResult(
            "artifact_valid", artifact_valid, None, None, None, "artifact checksum verification"
        )
    )
    decision_policy = dict(thresholds.get("_decision", {}))
    for name, rule in sorted(
        (name, rule) for name, rule in thresholds.items() if not name.startswith("_")
    ):
        candidate_value, incumbent_value = candidate.get(name), incumbent.get(name)
        if candidate_value is None:
            results.append(
                GateResult(
                    name,
                    None,
                    None,
                    incumbent_value,
                    float(rule.get("threshold", 0)),
                    "candidate metric unavailable",
                )
            )
            continue
        mode = rule.get("mode", "min")
        threshold = float(rule.get("threshold", 0))
        if mode == "min":
            passed = candidate_value >= threshold
        elif mode == "max":
            passed = candidate_value <= threshold
        elif mode == "max_regression":
            passed = incumbent_value is not None and candidate_value >= incumbent_value - threshold
        else:
            raise ValueError(f"unsupported gate mode: {mode}")
        results.append(
            GateResult(
                name,
                passed,
                candidate_value,
                incumbent_value,
                threshold,
                f"{model_type} gate using {mode}",
            )
        )
    if any(result.passed is False for result in results):
        return "reject", results
    if any(result.passed is None for result in results):
        return "insufficient_data", results
    if decision_policy.get("manual_review_required"):
        return "manual_review", results
    if decision_policy.get("shadow_required") or (
        decision_policy.get("require_live_evidence")
        and not decision_policy.get("live_evidence_available", False)
    ):
        return "shadow_only", results
    return "promote", results


def retraining_recommended(
    breaches: int,
    *,
    required_breaches: int,
    sample_size: int,
    minimum_sample_size: int,
    cooldown_elapsed: bool,
    active_run: bool,
) -> bool:
    return (
        breaches >= required_breaches
        and sample_size >= minimum_sample_size
        and cooldown_elapsed
        and not active_run
    )


def select_rollback_version(history: list[dict[str, Any]], failed_version: str) -> str | None:
    for item in sorted(history, key=lambda row: str(row["approved_at"]), reverse=True):
        if item["version"] != failed_version and item.get("artifact_valid") and item.get("healthy"):
            return str(item["version"])
    return None

"""Stable assignment, eligibility, exclusion, and lifecycle primitives."""

from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from nudgeiq.models.experiments import ExperimentStatus


def assignment_bucket(experiment_id: str, unit_id: str, salt: str) -> int:
    """Map an assignment unit into one of 10,000 stable buckets."""
    digest = sha256(f"{experiment_id}:{unit_id}:{salt}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 10_000


def variant_for_bucket(bucket: int, allocations: list[tuple[str, int]]) -> str:
    if not 0 <= bucket < 10_000:
        raise ValueError("assignment bucket must be in [0, 10000)")
    if sum(allocation for _, allocation in allocations) != 10_000:
        raise ValueError("variant allocations must total 10000")
    upper = 0
    for variant_id, allocation in allocations:
        upper += allocation
        if bucket < upper:
            return variant_id
    raise AssertionError("validated allocations did not cover assignment bucket")


@dataclass(frozen=True)
class EligibilityResult:
    eligible: bool
    reasons: tuple[str, ...]
    facts: dict[str, Any]


def evaluate_eligibility(rules: dict[str, Any], facts: dict[str, Any]) -> EligibilityResult:
    reasons: list[str] = []
    minimum_history = int(rules.get("minimum_history", 0))
    if int(facts.get("history_count", 0)) < minimum_history:
        reasons.append("insufficient_history")
    allowed_countries = set(rules.get("allowed_countries", []))
    if allowed_countries and facts.get("country") not in allowed_countries:
        reasons.append("country_not_eligible")
    excluded_users = set(rules.get("excluded_users", []))
    if facts.get("user_id") in excluded_users:
        reasons.append("explicit_user_exclusion")
    required_environment = rules.get("environment")
    if required_environment and facts.get("environment") != required_environment:
        reasons.append("environment_not_eligible")
    return EligibilityResult(not reasons, tuple(reasons), dict(facts))


def select_experiment(
    candidates: list[tuple[str, int]], occupied_exclusion_groups: set[str]
) -> str | None:
    """Pick by descending priority then stable ID; caller filters eligibility/status."""
    available = [item for item in candidates if item[0] not in occupied_exclusion_groups]
    if not available:
        return None
    return sorted(available, key=lambda item: (-item[1], item[0]))[0][0]


VALID_TRANSITIONS: dict[ExperimentStatus, set[ExperimentStatus]] = {
    ExperimentStatus.DRAFT: {
        ExperimentStatus.SCHEDULED,
        ExperimentStatus.ACTIVE,
        ExperimentStatus.CANCELLED,
    },
    ExperimentStatus.SCHEDULED: {
        ExperimentStatus.ACTIVE,
        ExperimentStatus.CANCELLED,
    },
    ExperimentStatus.ACTIVE: {
        ExperimentStatus.PAUSED,
        ExperimentStatus.COMPLETED,
        ExperimentStatus.CANCELLED,
    },
    ExperimentStatus.PAUSED: {
        ExperimentStatus.ACTIVE,
        ExperimentStatus.COMPLETED,
        ExperimentStatus.CANCELLED,
    },
    ExperimentStatus.COMPLETED: set(),
    ExperimentStatus.CANCELLED: set(),
}


def validate_status_transition(current: ExperimentStatus, target: ExperimentStatus) -> None:
    if target not in VALID_TRANSITIONS[current]:
        raise ValueError(f"invalid experiment status transition: {current.value} -> {target.value}")


IMMUTABLE_ACTIVE_FIELDS = frozenset(
    {
        "assignment_salt",
        "primary_metric",
        "attribution_configuration",
        "variants",
        "allocation_basis_points",
        "model_versions",
        "policy_versions",
    }
)


def validate_active_update(changed_fields: set[str]) -> None:
    blocked = changed_fields & IMMUTABLE_ACTIVE_FIELDS
    if blocked:
        raise ValueError(
            "active experiment configuration is immutable: " + ", ".join(sorted(blocked))
        )

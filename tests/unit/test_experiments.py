"""Manually verifiable experiment assignment, analysis, attribution, and replay tests."""

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from nudgeiq.experiments.analysis import (
    binary_metric_comparison,
    bootstrap_mean_difference,
    conclusion_state,
    evaluate_guardrails,
    sample_ratio_mismatch,
    user_level_variant_metrics,
)
from nudgeiq.experiments.assignment import (
    assignment_bucket,
    evaluate_eligibility,
    select_experiment,
    validate_active_update,
    validate_status_transition,
    variant_for_bucket,
)
from nudgeiq.experiments.attribution import ImpressionTouch, last_qualifying_impression
from nudgeiq.experiments.replay import replay_run_id, should_trigger_request
from nudgeiq.experiments.schemas import (
    ExperimentConfiguration,
    OnlineEventPayload,
    ReplayConfiguration,
    VariantConfiguration,
)
from nudgeiq.models.experiments import ExperimentStatus


def variants() -> list[VariantConfiguration]:
    return [
        VariantConfiguration(name="control", allocation_basis_points=5000, is_control=True),
        VariantConfiguration(name="ranked", allocation_basis_points=5000),
    ]


def test_experiment_configuration_requires_exact_allocation_and_one_control() -> None:
    config = ExperimentConfiguration(name="test", assignment_salt="salt", variants=variants())
    assert sum(item.allocation_basis_points for item in config.variants) == 10_000
    with pytest.raises(ValidationError, match="total exactly 10000"):
        ExperimentConfiguration(
            name="bad",
            assignment_salt="salt",
            variants=[
                VariantConfiguration(name="a", allocation_basis_points=4000, is_control=True),
                VariantConfiguration(name="b", allocation_basis_points=5000),
            ],
        )
    with pytest.raises(ValidationError, match="exactly one control"):
        ExperimentConfiguration(
            name="bad",
            assignment_salt="salt",
            variants=[
                VariantConfiguration(name="a", allocation_basis_points=5000),
                VariantConfiguration(name="b", allocation_basis_points=5000),
            ],
        )


def test_promotion_variant_requires_model_and_policy() -> None:
    with pytest.raises(ValidationError, match="require uplift model"):
        VariantConfiguration(name="promotion", allocation_basis_points=5000, promotion_enabled=True)


def test_sha_assignment_is_stable_and_bucketed() -> None:
    first = assignment_bucket("experiment", "user-1", "salt")
    assert first == assignment_bucket("experiment", "user-1", "salt")
    assert 0 <= first < 10_000
    assert first != assignment_bucket("experiment", "user-2", "salt")


@pytest.mark.parametrize(
    ("bucket", "expected"), [(0, "control"), (4999, "control"), (5000, "ranked"), (9999, "ranked")]
)
def test_assignment_boundaries(bucket: int, expected: str) -> None:
    assert variant_for_bucket(bucket, [("control", 5000), ("ranked", 5000)]) == expected


def test_assignment_rejects_invalid_buckets_and_allocation() -> None:
    with pytest.raises(ValueError, match="bucket"):
        variant_for_bucket(10_000, [("control", 5000), ("ranked", 5000)])
    with pytest.raises(ValueError, match="total"):
        variant_for_bucket(1, [("control", 4000), ("ranked", 5000)])


def test_eligibility_returns_structured_reasons() -> None:
    result = evaluate_eligibility(
        {
            "minimum_history": 3,
            "allowed_countries": ["US"],
            "excluded_users": ["u1"],
            "environment": "production",
        },
        {"user_id": "u1", "history_count": 1, "country": "CA", "environment": "test"},
    )
    assert not result.eligible
    assert set(result.reasons) == {
        "insufficient_history",
        "country_not_eligible",
        "explicit_user_exclusion",
        "environment_not_eligible",
    }


def test_exclusion_selection_is_priority_then_id() -> None:
    assert select_experiment([("b", 1), ("a", 1), ("c", 3)], set()) == "c"
    assert select_experiment([("b", 1), ("a", 1)], set()) == "a"
    assert select_experiment([("a", 1)], {"a"}) is None


def test_lifecycle_and_active_immutability() -> None:
    validate_status_transition(ExperimentStatus.DRAFT, ExperimentStatus.SCHEDULED)
    validate_status_transition(ExperimentStatus.SCHEDULED, ExperimentStatus.ACTIVE)
    validate_status_transition(ExperimentStatus.DRAFT, ExperimentStatus.ACTIVE)
    validate_status_transition(ExperimentStatus.ACTIVE, ExperimentStatus.PAUSED)
    with pytest.raises(ValueError, match="invalid"):
        validate_status_transition(ExperimentStatus.COMPLETED, ExperimentStatus.ACTIVE)
    with pytest.raises(ValueError, match="immutable"):
        validate_active_update({"assignment_salt"})
    validate_active_update({"description"})


def test_event_schema_enforces_supported_type_awareness_and_nonnegative_values() -> None:
    now = datetime.now(UTC)
    event = OnlineEventPayload(event_id="e", user_id="u", event_type="click", timestamp=now)
    assert event.timestamp.tzinfo is not None
    with pytest.raises(ValidationError, match="unsupported"):
        OnlineEventPayload(event_id="e", user_id="u", event_type="rating", timestamp=now)
    with pytest.raises(ValidationError, match="timezone-aware"):
        OnlineEventPayload(
            event_id="e", user_id="u", event_type="click", timestamp=datetime(2026, 1, 1)
        )
    with pytest.raises(ValidationError):
        OnlineEventPayload(
            event_id="e", user_id="u", event_type="purchase", timestamp=now, revenue=-1
        )


def test_last_touch_requires_same_user_item_precedence_and_window() -> None:
    outcome = datetime(2026, 7, 22, 12, tzinfo=UTC)
    touches = [
        ImpressionTouch("older", "u", "i", outcome - timedelta(minutes=10)),
        ImpressionTouch("latest", "u", "i", outcome - timedelta(minutes=1)),
        ImpressionTouch("future", "u", "i", outcome + timedelta(seconds=1)),
        ImpressionTouch("other", "x", "i", outcome - timedelta(seconds=1)),
    ]
    selected = last_qualifying_impression(
        touches,
        user_id="u",
        item_id="i",
        outcome_timestamp=outcome,
        window_seconds=1800,
    )
    assert selected and selected.impression_id == "latest"
    assert (
        last_qualifying_impression(
            touches,
            user_id="u",
            item_id="i",
            outcome_timestamp=outcome,
            window_seconds=30,
        )
        is None
    )


def test_last_touch_tie_breaking_is_deterministic() -> None:
    timestamp = datetime(2026, 7, 22, 12, tzinfo=UTC)
    touches = [
        ImpressionTouch("a", "u", "i", timestamp),
        ImpressionTouch("b", "u", "i", timestamp),
    ]
    selected = last_qualifying_impression(
        touches,
        user_id="u",
        item_id="i",
        outcome_timestamp=timestamp + timedelta(seconds=1),
        window_seconds=10,
    )
    assert selected and selected.impression_id == "b"


def test_binary_lift_matches_manual_rates() -> None:
    comparison = binary_metric_comparison(10, 100, 15, 100)
    assert comparison.control_rate == 0.10
    assert comparison.treatment_rate == 0.15
    assert comparison.absolute_difference == pytest.approx(0.05)
    assert comparison.relative_lift == pytest.approx(0.5)
    assert comparison.control_users == comparison.treatment_users == 100


def test_bootstrap_is_assignment_unit_deterministic() -> None:
    first = bootstrap_mean_difference([0, 1], [2, 3], samples=100, seed=7)
    second = bootstrap_mean_difference([0, 1], [2, 3], samples=100, seed=7)
    assert first == second
    assert first["difference"] == 2.0


def test_srm_uses_assignment_counts_and_flags_extreme_imbalance() -> None:
    small = sample_ratio_mismatch({"a": 2, "b": 1}, {"a": 5000, "b": 5000})
    assert small["status"] == "insufficient_sample_size"
    warning = sample_ratio_mismatch({"a": 90, "b": 10}, {"a": 5000, "b": 5000})
    assert warning["status"] == "warning"
    assert warning["expected"] == {"a": 50.0, "b": 50.0}


def test_guardrails_and_conclusions_block_false_winners() -> None:
    guardrails = evaluate_guardrails(
        {"latency": 120.0}, {"latency": {"operator": "max", "threshold": 100, "critical": True}}
    )
    assert guardrails["latency"]["violated"] is True
    assert (
        conclusion_state(
            sample_size=100,
            primary_difference=0.1,
            primary_p_value=0.01,
            srm_status="ok",
            guardrails=guardrails,
        )
        == "guardrail violation"
    )
    assert (
        conclusion_state(
            sample_size=100,
            primary_difference=0.1,
            primary_p_value=0.01,
            srm_status="warning",
            guardrails={},
        )
        == "sample-ratio mismatch"
    )
    assert (
        conclusion_state(
            sample_size=100,
            primary_difference=0.1,
            primary_p_value=0.01,
            srm_status="ok",
            guardrails={},
            replay=True,
        )
        == "replay-only result"
    )


def test_user_level_metrics_do_not_treat_impressions_as_users() -> None:
    rows = [
        {"variant_id": "a", "user_id": "u1", "exposed": True, "impressions": 10, "click": True},
        {"variant_id": "a", "user_id": "u1", "exposed": True, "impressions": 5},
        {"variant_id": "a", "user_id": "u2", "exposed": False, "purchase": True, "revenue": 20},
    ]
    metrics = user_level_variant_metrics(rows)["a"]
    assert metrics["assigned_users"] == 2
    assert metrics["exposed_users"] == 1
    assert metrics["impressions"] == 15
    assert metrics["click_through_rate"] == 1
    assert metrics["conversion_rate"] == 0.5


def test_replay_trigger_policy_and_identity() -> None:
    config = ReplayConfiguration(
        trigger_event_types=("view",), minimum_request_interval_seconds=60, seed=7
    )
    now = datetime.now(UTC)
    assert should_trigger_request("view", now, None, config)
    assert not should_trigger_request("click", now, None, config)
    assert not should_trigger_request("view", now, now - timedelta(seconds=59), config)
    assert should_trigger_request("view", now, now - timedelta(seconds=60), config)
    assert replay_run_id("dataset", "experiment", config) == replay_run_id(
        "dataset", "experiment", config
    )

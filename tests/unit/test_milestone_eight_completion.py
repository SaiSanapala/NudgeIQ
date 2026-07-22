"""Manual examples for the focused Milestone 8 completion additions."""

import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from nudgeiq.load_testing import evaluate_load_acceptance, parse_locust_stats
from nudgeiq.monitoring.advanced import (
    delayed_quality_metrics,
    experiment_integrity_metrics,
    policy_metrics,
    popularity_band_metrics,
    replay_integrity_metrics,
    retrieval_source_metrics,
)
from nudgeiq.monitoring.reference_profiles import feature_profile
from nudgeiq.monitoring.schemas import MetricResult
from nudgeiq.monitoring.service import enforce_minimum_sample
from nudgeiq.shadow.service import shadow_sample_bucket, should_shadow


def row(**values: object) -> SimpleNamespace:
    return SimpleNamespace(**values)


def test_shadow_sampling_is_deterministic_and_bounded() -> None:
    first = shadow_sample_bucket("deployment", "user", "request")
    assert first == shadow_sample_bucket("deployment", "user", "request")
    assert 0 <= first < 10_000
    assert not should_shadow("deployment", "user", "request", 0)
    assert should_shadow("deployment", "user", "request", 10_000)
    with pytest.raises(ValueError, match="between"):
        should_shadow("deployment", "user", "request", 10_001)


def test_reference_profiles_contain_manual_numeric_and_categorical_statistics() -> None:
    numeric = feature_profile([1.0, 2.0, 3.0, None])
    assert numeric["count"] == 4 and numeric["missing_count"] == 1
    assert numeric["mean"] == pytest.approx(2.0)
    assert numeric["minimum"] == 1.0 and numeric["maximum"] == 3.0
    assert sum(numeric["histogram_counts"]) == 3
    categorical = feature_profile(["a", "a", "b", None])
    assert categorical["category_frequencies"] == {"a": 2, "b": 1}
    assert categorical["rare_categories"] == ["b"]


def _monitor_data() -> dict[str, object]:
    displayed_at = datetime(2026, 1, 1, tzinfo=UTC)
    request = row(
        recommendation_request_id="r1",
        retrieval_configuration_id="config",
        variant_id="v1",
    )
    impressions = [
        row(
            impression_id="i1",
            recommendation_request_id="r1",
            item_id="a",
            rank=1,
            retrieval_sources=["als", "popularity"],
            source_ranks={"als": 2, "popularity": 1},
            provenance={"fallback": False},
            displayed_at=displayed_at,
        ),
        row(
            impression_id="i2",
            recommendation_request_id="r1",
            item_id="b",
            rank=2,
            retrieval_sources=["als"],
            source_ranks={"als": 1},
            provenance={"fallback": False},
            displayed_at=displayed_at,
        ),
    ]
    events = [
        row(
            event_id="e1",
            user_id="u1",
            recommendation_request_id="r1",
            impression_id="i1",
            item_id="a",
            event_type="click",
            event_timestamp=displayed_at + timedelta(minutes=1),
        )
    ]
    return {
        "requests": [request],
        "impressions": impressions,
        "events": events,
        "events_ingestion_order": events,
        "promotions": [],
        "assignments": [],
        "variants": [],
        "popularity_profiles": {
            "config": {
                "profile_version": "train-popularity:dataset",
                "training_counts": {"a": 8, "b": 2},
            }
        },
    }


def test_delayed_quality_and_source_contribution_are_manually_verifiable() -> None:
    data = _monitor_data()
    delayed = {
        metric.name: metric for metric in delayed_quality_metrics(data, {"k_values": [1, 2]})
    }
    assert delayed["delayed_quality.precision@1"].value == 1.0
    assert delayed["delayed_quality.recall@1"].value == 1.0
    assert delayed["delayed_quality.mrr"].value == 1.0
    sources = {metric.name: metric for metric in retrieval_source_metrics(data, {})}
    assert sources["retrieval_source.als.candidates"].value == 2.0
    assert sources["retrieval_source.popularity.unique_contribution"].value == 0.0
    assert sources["retrieval_source.overlap.als.popularity"].value == pytest.approx(0.5)


def test_delayed_quality_rejects_pre_display_and_late_outcomes() -> None:
    data = _monitor_data()
    event = data["events"][0]  # type: ignore[index]
    impression = data["impressions"][0]  # type: ignore[index]
    event.event_timestamp = impression.displayed_at - timedelta(seconds=1)
    before = {metric.name: metric for metric in delayed_quality_metrics(data, {"k_values": [1]})}
    assert before["delayed_quality.recall@1"].value == 0.0
    event.event_timestamp = impression.displayed_at + timedelta(hours=2)
    late = {
        metric.name: metric
        for metric in delayed_quality_metrics(
            data, {"k_values": [1], "attribution_window_seconds": 3600}
        )
    }
    assert late["delayed_quality.recall@1"].value == 0.0


def test_training_popularity_bands_and_integrity_monitors() -> None:
    data = _monitor_data()
    bands = {metric.name: metric for metric in popularity_band_metrics(data, {})}
    assert bands["popularity_band.head.exposure_share"].value == pytest.approx(0.5)
    assert bands["popularity_band.long_tail.exposure_share"].value == pytest.approx(0.5)

    assignment = row(assignment_id="a1", user_id="u1", variant_id="v1")
    request = row(experiment_id="x", assignment_id="a1", variant_id="v2")
    integrity_data = {"assignments": [assignment], "requests": [request], "variants": []}
    integrity = {
        metric.name: metric
        for metric in experiment_integrity_metrics(integrity_data, {"minimum_sample_size": 50})
    }
    assert integrity["experiment_integrity.cross_variant_exposure"].status == "breach"

    replay = replay_integrity_metrics(
        {
            "events_ingestion_order": [
                row(user_id="u", event_id="2", event_timestamp=datetime(2026, 1, 2, tzinfo=UTC)),
                row(user_id="u", event_id="1", event_timestamp=datetime(2026, 1, 1, tzinfo=UTC)),
            ],
            "requests": [],
        },
        {},
    )
    assert replay[0].status == "breach" and replay[0].value == 1.0


def test_policy_monitor_refuses_observational_causal_metrics() -> None:
    metrics = policy_metrics(
        {
            "promotions": [
                row(
                    offered=True,
                    expected_cost=1.0,
                    expected_incremental_profit=2.0,
                    estimated_uplift=0.1,
                    reason="profit threshold",
                )
            ]
        },
        {},
    )
    causal = next(metric for metric in metrics if metric.name == "policy.causal_metrics")
    assert causal.status == "unavailable"
    assert causal.metadata["causal_metrics_computed"] is False


def test_sustained_load_report_parsing_and_acceptance(tmp_path: Path) -> None:
    path = tmp_path / "stats.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "Name",
                "Request Count",
                "Failure Count",
                "Requests/s",
                "50%",
                "95%",
                "99%",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "Name": "Aggregated",
                "Request Count": 100,
                "Failure Count": 1,
                "Requests/s": 10,
                "50%": 20,
                "95%": 80,
                "99%": 100,
            }
        )
    metrics = parse_locust_stats(path)
    assert metrics["error_rate"] == pytest.approx(0.01)
    outcome = evaluate_load_acceptance(
        metrics,
        {"database_pool_timeout_count": 0, "readiness_status": "healthy"},
        {
            "p95_latency_ms_max": 100,
            "unexpected_failure_rate_max": 0.01,
            "pool_timeout_count_max": 0,
            "readiness_must_remain_healthy": True,
        },
    )
    assert outcome["passed"] is True and outcome["capacity_certification"] is False
    incomplete = evaluate_load_acceptance(
        metrics,
        {
            "readiness_status": "healthy",
            "unavailable_metrics": ["database pool timeout counter is not instrumented"],
        },
        {
            "p95_latency_ms_max": 100,
            "unexpected_failure_rate_max": 0.01,
            "pool_timeout_count_max": 0,
            "readiness_must_remain_healthy": True,
        },
    )
    assert incomplete["passed"] is True
    assert incomplete["complete_evidence"] is False
    assert incomplete["checks"]["database_pool_timeouts"] is None


def test_first_class_monitor_minimum_sample_is_not_reported_healthy() -> None:
    result = enforce_minimum_sample([MetricResult("quality", 0.0, "healthy", sample_size=2)], 20)[0]
    assert result.status == "insufficient_data"
    assert result.value == 0.0
    assert result.metadata["minimum_sample_size"] == 20

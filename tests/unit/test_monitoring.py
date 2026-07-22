"""Manually verifiable operational monitoring and safety checks."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from nudgeiq.monitoring.alerts import alert_key, resolve_after_healthy, should_alert, utc_now
from nudgeiq.monitoring.drift import (
    categorical_js_divergence,
    drift_status,
    population_stability_index,
    unseen_category_rate,
)
from nudgeiq.monitoring.metrics import (
    concentration,
    duplicate_rate,
    long_tail_exposure,
    percentiles,
)
from nudgeiq.monitoring.reports import verify_monitoring_report, write_monitoring_report
from nudgeiq.monitoring.schemas import MetricResult, MonitoringWindow, ThresholdRule, evaluate_rule
from nudgeiq.monitoring.service import monitor_feature_vectors, replay_is_stalled
from nudgeiq.pipelines.promotion import (
    evaluate_promotion_gates,
    retraining_recommended,
    select_rollback_version,
)
from nudgeiq.pipelines.schedules import SCHEDULES
from nudgeiq.pipelines.shadow import compare_outputs, rank_correlation, top_k_overlap
from nudgeiq.recommendation.artifacts import ArtifactError


def test_monitoring_window_and_threshold_minimum_sample() -> None:
    end = datetime(2026, 7, 22, tzinfo=UTC)
    window = MonitoringWindow.trailing("24h", end=end)
    assert window.start == end - timedelta(hours=24)
    assert window.end == end
    with pytest.raises(ValueError, match="positive"):
        MonitoringWindow.trailing("0m", end=end)
    with pytest.raises(ValueError, match="positive duration"):
        MonitoringWindow.trailing("invalid", end=end)
    with pytest.raises(ValueError, match="aware timestamps"):
        MonitoringWindow(datetime(2026, 7, 21), datetime(2026, 7, 22))

    rule = ThresholdRule(
        metric="rejection_rate",
        comparison="max",
        threshold=0.02,
        severity="critical",
        minimum_sample_size=10,
        response_recommendation="inspect rejections",
    )
    assert evaluate_rule(0.5, 9, rule).status == "insufficient_data"
    breach = evaluate_rule(0.03, 100, rule)
    assert (breach.status, breach.severity, breach.threshold) == ("breach", "critical", 0.02)
    assert evaluate_rule(0.01, 100, rule).status == "healthy"
    disabled = ThresholdRule("disabled", 1.0, "max", enabled=False)
    assert evaluate_rule(100.0, 1, disabled).status == "disabled"


def test_system_and_recommendation_metrics_are_manual() -> None:
    assert percentiles([1.0, 2.0, 3.0, 4.0])["p50"] == pytest.approx(2.5)
    assert percentiles([]) == {"p50": None, "p95": None, "p99": None}
    assert concentration(["a", "a", "b", "c"]) == 0.5
    assert duplicate_rate([["a", "a", "b", "c"]]) == 0.25
    assert duplicate_rate([]) == 0.0
    assert long_tail_exposure(["a", "b", "b"], {"a": "head", "b": "long_tail"})[
        "long_tail"
    ] == pytest.approx(2 / 3)


def test_numeric_and_categorical_drift() -> None:
    reference = [float(value) for value in range(100)]
    assert population_stability_index(reference, reference) == pytest.approx(0.0)
    numeric_drift = population_stability_index(reference, [value + 1000 for value in reference])
    assert numeric_drift is not None and numeric_drift > 1.0
    assert categorical_js_divergence(["a", "b"], ["a", "b"]) == pytest.approx(0.0)
    category_drift = categorical_js_divergence(["a"] * 10, ["b"] * 10)
    assert category_drift is not None and category_drift > 0.5
    assert unseen_category_rate(["a", "b"], ["b", "c", "c"]) == pytest.approx(2 / 3)
    assert drift_status(1.0, warning=0.1, critical=0.2, sample_size=4, minimum_sample_size=5) == (
        "insufficient_data"
    )


def test_feature_drift_uses_type_specific_statistics() -> None:
    config = {
        "minimum_sample_size": 2,
        "numeric_drift": {"warning": 0.1, "critical": 0.2},
        "categorical_drift": {"warning": 0.1, "critical": 0.2},
    }
    metrics = monitor_feature_vectors(
        {"score": [0.0, 0.1, 0.2, 0.3], "category": ["a", "a", "b", "b"]},
        {"score": [10.0, 11.0, 12.0, 13.0], "category": ["c", "c", "c", "c"]},
        config,
    )
    assert [item.metadata["method"] for item in metrics] == ["jensen_shannon", "psi"]
    assert all(item.status == "critical" for item in metrics)


def test_alert_deduplication_and_resolution() -> None:
    metric = MetricResult("error_rate", 0.2, "breach", "critical", 0.05, 100)
    assert should_alert(metric)
    assert alert_key("system", metric, "api") == alert_key("system", metric, "api")
    assert resolve_after_healthy("open", 1, required=2) == "open"
    assert resolve_after_healthy("open", 2, required=2) == "resolved"
    assert utc_now().tzinfo is not None


def test_replay_stall_detection() -> None:
    now = datetime(2026, 7, 22, tzinfo=UTC)
    assert replay_is_stalled(
        "running", now - timedelta(hours=2), now=now, threshold=timedelta(hours=1)
    )
    assert not replay_is_stalled(
        "completed", now - timedelta(hours=2), now=now, threshold=timedelta(hours=1)
    )


def test_promotion_gates_protect_test_and_insufficient_evidence() -> None:
    rules = {"ndcg_at_10": {"mode": "min", "threshold": 0.2}}
    decision, results = evaluate_promotion_gates(
        "ranking", {"ndcg_at_10": 0.25}, {}, rules, artifact_valid=True
    )
    assert decision == "promote"
    assert all(result.passed for result in results)
    assert (
        evaluate_promotion_gates(
            "ranking", {"ndcg_at_10": 1.0}, {}, rules, artifact_valid=True, test_split_used=True
        )[0]
        == "reject"
    )
    assert evaluate_promotion_gates("ranking", {}, {}, rules, artifact_valid=True)[0] == (
        "insufficient_data"
    )


def test_retraining_cooldown_and_rollback_selection() -> None:
    assert retraining_recommended(
        3,
        required_breaches=3,
        sample_size=100,
        minimum_sample_size=50,
        cooldown_elapsed=True,
        active_run=False,
    )
    assert not retraining_recommended(
        3,
        required_breaches=3,
        sample_size=100,
        minimum_sample_size=50,
        cooldown_elapsed=False,
        active_run=False,
    )
    history = [
        {"version": "bad", "approved_at": "2026-07-22", "artifact_valid": True, "healthy": True},
        {"version": "good", "approved_at": "2026-07-21", "artifact_valid": True, "healthy": True},
    ]
    assert select_rollback_version(history, "bad") == "good"


def test_shadow_comparison_is_rank_aware() -> None:
    assert top_k_overlap(["a", "b", "c"], ["a", "c", "x"], 3) == pytest.approx(2 / 3)
    assert rank_correlation(["a", "b", "c"], ["a", "b", "c"]) == 1.0
    assert rank_correlation(["a"], ["z"]) is None
    result = compare_outputs(["a", "b", "c"], ["a", "c", "x"])
    assert result["candidate_overlap"] == pytest.approx(0.5)
    assert result["overlap_at_10"] == pytest.approx(2 / 3)


def test_monitoring_report_checksum_and_idempotency(tmp_path: Path) -> None:
    path = tmp_path / "monitoring-run"
    summary = {
        "monitoring_type": "system",
        "status": "healthy",
        "window": {"start": "2026-07-21", "end": "2026-07-22"},
    }
    metrics = [
        {
            "name": "error_rate",
            "value": 0.0,
            "status": "healthy",
            "severity": "info",
            "threshold": 0.05,
            "sample_size": 100,
            "segment": "all",
        }
    ]
    first = write_monitoring_report(path, summary, metrics, [])
    second = write_monitoring_report(path, summary, metrics, [])
    assert first == second == verify_monitoring_report(path)
    with pytest.raises(FileExistsError, match="different content"):
        write_monitoring_report(path, {**summary, "status": "warning"}, metrics, [])
    (path / "summary.json").write_text(json.dumps({"corrupt": True}))
    with pytest.raises(ArtifactError, match="checksum"):
        verify_monitoring_report(path)
    missing = tmp_path / "missing-report"
    missing.mkdir()
    with pytest.raises(ArtifactError, match="missing"):
        verify_monitoring_report(missing)
    (missing / "manifest.json").write_text("not-json")
    with pytest.raises(ArtifactError, match="invalid"):
        verify_monitoring_report(missing)


def test_schedules_are_disabled_by_default() -> None:
    assert len(SCHEDULES) == 7
    assert all(not schedule["enabled"] for schedule in SCHEDULES.values())

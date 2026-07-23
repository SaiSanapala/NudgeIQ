"""Versioned batch monitoring with persisted metrics and alert evaluation."""

import json
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

from nudgeiq.models.operations import Alert, AlertStatus, MonitoringMetric, MonitoringRun, RunStatus
from nudgeiq.monitoring.advanced import first_class_metrics
from nudgeiq.monitoring.alerts import alert_key, should_alert
from nudgeiq.monitoring.drift import (
    categorical_js_divergence,
    drift_status,
    missingness_change,
    numeric_wasserstein_distance,
    population_stability_index,
    unseen_category_rate,
)
from nudgeiq.monitoring.metrics import concentration, percentiles
from nudgeiq.monitoring.prometheus import record_operation
from nudgeiq.monitoring.reports import write_monitoring_report
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.monitoring.schemas import MetricResult, MonitoringWindow, ThresholdRule, evaluate_rule


def _identifier(prefix: str, payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return f"{prefix}-{sha256(encoded.encode()).hexdigest()[:20]}"


def load_monitoring_configuration(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text()))


def monitor_feature_vectors(
    reference: dict[str, list[Any]], current: dict[str, list[Any]], configuration: dict[str, Any]
) -> list[MetricResult]:
    minimum = int(configuration.get("minimum_sample_size", 20))
    results: list[MetricResult] = []
    for name in sorted(set(reference) & set(current)):
        first, second = reference[name], current[name]
        present = [value for value in first + second if value is not None]
        numeric = bool(present) and all(isinstance(value, (int, float)) for value in present)
        method = "psi" if numeric else "jensen_shannon"
        thresholds = configuration.get(
            "numeric_drift" if numeric else "categorical_drift",
            {"warning": 0.1, "critical": 0.25},
        )
        value = (
            population_stability_index(
                [float(value) for value in first if value is not None],
                [float(value) for value in second if value is not None],
            )
            if numeric
            else categorical_js_divergence([str(v) for v in first], [str(v) for v in second])
        )
        status = drift_status(
            value,
            warning=float(thresholds["warning"]),
            critical=float(thresholds["critical"]),
            sample_size=len(second),
            minimum_sample_size=minimum,
        )
        reference_missing, current_missing, absolute_missing, relative_missing = missingness_change(
            first, second
        )
        metadata: dict[str, Any] = {
            "method": method,
            "reference_sample_size": len(first),
            "reference_missingness_rate": reference_missing,
            "current_missingness_rate": current_missing,
            "absolute_missingness_change": absolute_missing,
            "relative_missingness_change": relative_missing,
        }
        if numeric:
            metadata["wasserstein_distance"] = numeric_wasserstein_distance(
                [float(value) for value in first if value is not None],
                [float(value) for value in second if value is not None],
            )
        if not numeric:
            metadata["unseen_category_rate"] = unseen_category_rate(
                [str(v) for v in first], [str(v) for v in second]
            )
        results.append(
            MetricResult(
                f"feature_drift.{name}",
                value,
                status,
                status if status in {"warning", "critical"} else "info",
                float(thresholds["warning"]),
                len(second),
                metadata=metadata,
            )
        )
    return results


def _metric_payload(metric: MetricResult) -> dict[str, Any]:
    return {
        "name": metric.name,
        "value": metric.value,
        "status": metric.status,
        "severity": metric.severity,
        "threshold": metric.threshold,
        "sample_size": metric.sample_size,
        "segment": metric.segment,
        "metadata": metric.metadata,
    }


def enforce_minimum_sample(
    metrics: list[MetricResult], minimum_sample_size: int
) -> list[MetricResult]:
    """Prevent small first-class monitor samples from being labelled healthy."""
    return [
        replace(
            metric,
            status="insufficient_data",
            severity="info",
            metadata={
                **metric.metadata,
                "reason": "sample size is below the configured minimum",
                "minimum_sample_size": minimum_sample_size,
            },
        )
        if metric.status == "healthy" and metric.sample_size < minimum_sample_size
        else metric
        for metric in metrics
    ]


async def run_monitoring(
    repository: MonitoringRepository,
    *,
    monitoring_type: str,
    window: MonitoringWindow,
    configuration: dict[str, Any],
    artifact_root: Path,
    subject: dict[str, str | None] | None = None,
) -> MonitoringRun:
    subject = subject or {}
    identifier = _identifier(
        "monitoring",
        {
            "type": monitoring_type,
            "window": [window.start, window.end],
            "configuration": configuration,
            "subject": subject,
        },
    )
    existing = await repository.get_run(identifier)
    if existing:
        return existing
    started = datetime.now(UTC)
    row = MonitoringRun(
        monitoring_run_id=identifier,
        monitoring_type=monitoring_type,
        dataset_version_id=subject.get("dataset_version_id"),
        model_version_id=subject.get("model_version_id"),
        policy_version_id=subject.get("policy_version_id"),
        experiment_id=subject.get("experiment_id"),
        replay_run_id=subject.get("replay_run_id"),
        current_window_start=window.start,
        current_window_end=window.end,
        status=RunStatus.RUNNING.value,
        started_at=started,
        configuration=configuration,
        summary={},
    )
    await repository.add_run(row, [])
    await repository.commit()
    try:
        data = await repository.window_counts(window.start, window.end, subject)
        if monitoring_type == "feature_drift":
            if not configuration.get("reference_features") and subject.get("model_version_id"):
                from nudgeiq.monitoring.reference_profiles import (
                    current_feature_values,
                    load_reference_profile,
                )
                from nudgeiq.repositories.recommendation import RecommendationRepository

                reference_record = await repository.active_reference_profile(
                    subject["model_version_id"] or ""
                )
                if reference_record:
                    profile = load_reference_profile(reference_record)
                    current_values, unavailable = await current_feature_values(
                        RecommendationRepository(repository.session),
                        subject["model_version_id"] or "",
                        window.start,
                        window.end,
                    )
                    configuration = {
                        **configuration,
                        "reference_profile_id": reference_record.reference_profile_id,
                        "reference_features": {
                            name: details.get("values", [])
                            for name, details in profile["features"].items()
                        },
                        "current_features": current_values,
                        "unavailable_features": unavailable,
                    }
                    row.reference_window_start = reference_record.reference_window_start
                    row.reference_window_end = reference_record.reference_window_end
            reference = configuration.get("reference_features")
            current = configuration.get("current_features")
            if isinstance(reference, dict) and isinstance(current, dict):
                metrics = monitor_feature_vectors(reference, current, configuration)
                metrics.extend(
                    MetricResult(
                        f"feature_drift.{name}",
                        None,
                        "insufficient_data",
                        sample_size=0,
                        metadata={
                            "reason": reason,
                            "required_instrumentation": (
                                "persist point-in-time feature values for serving or replay"
                            ),
                        },
                    )
                    for name, reason in sorted(
                        dict(configuration.get("unavailable_features", {})).items()
                    )
                )
            else:
                metrics = [
                    MetricResult(
                        "feature_drift.status",
                        None,
                        "insufficient_data",
                        sample_size=0,
                        metadata={
                            "reason": "no approved active reference profile is available",
                            "required_action": "build and approve a reference profile",
                        },
                    )
                ]
        else:
            metrics = first_class_metrics(
                monitoring_type, data, configuration
            ) or _calculate_metrics(monitoring_type, data, configuration)
            if monitoring_type in {
                "delayed_quality",
                "retrieval_sources",
                "popularity_bands",
                "experiment_integrity",
                "policy",
                "replay_integrity",
            }:
                metrics = enforce_minimum_sample(
                    metrics, int(configuration.get("minimum_sample_size", 1))
                )
        if monitoring_type in {"replay", "replay_integrity"} and subject.get("replay_run_id"):
            replay = await repository.get_replay(subject["replay_run_id"] or "")
            if replay:
                replay_status = getattr(replay.status, "value", str(replay.status))
                metrics.extend(
                    [
                        MetricResult(
                            "replay.events_processed",
                            float(replay.processed_event_count),
                            "healthy",
                            sample_size=replay.processed_event_count,
                        ),
                        MetricResult(
                            "replay.events_failed",
                            float(replay.failed_event_count),
                            "healthy" if replay.failed_event_count == 0 else "breach",
                            "warning" if replay.failed_event_count else "info",
                            sample_size=replay.processed_event_count,
                        ),
                        MetricResult(
                            "replay.stalled",
                            float(
                                replay_is_stalled(
                                    replay_status,
                                    replay.last_event_timestamp,
                                    now=datetime.now(UTC),
                                    threshold=timedelta(
                                        seconds=int(configuration.get("replay_stall_seconds", 3600))
                                    ),
                                )
                            ),
                            "healthy",
                            sample_size=replay.processed_event_count,
                        ),
                    ]
                )
        alerts = await _persist_alerts(
            repository,
            row,
            metrics,
            healthy_checks_required=int(configuration.get("healthy_checks_to_resolve", 2)),
        )
        overall = (
            "critical"
            if any(
                metric.status in {"breach", "critical"} and metric.severity == "critical"
                for metric in metrics
            )
            else "warning"
            if any(metric.status in {"breach", "warning", "critical"} for metric in metrics)
            else "insufficient_data"
            if any(metric.status == "insufficient_data" for metric in metrics)
            else "healthy"
        )
        summary = {
            "monitoring_run_id": identifier,
            "monitoring_type": monitoring_type,
            "status": overall,
            "window": {"start": window.start.isoformat(), "end": window.end.isoformat()},
            "sample_size": int(data.get("event_count", 0)) + int(data.get("request_count", 0)),
            "subject": subject,
            "configuration": configuration,
            "alerts": alerts,
            "limitations": [
                "drift is diagnostic evidence, not proof of model performance degradation"
            ],
        }
        metric_rows = [
            MonitoringMetric(
                metric_id=_identifier("metric", [identifier, metric.name, metric.segment]),
                monitoring_run_id=identifier,
                metric_name=metric.name,
                metric_value=metric.value,
                threshold=metric.threshold,
                status=metric.status,
                severity=metric.severity,
                segment=metric.segment,
                sample_size=metric.sample_size,
                metadata_=metric.metadata,
            )
            for metric in metrics
        ]
        repository.session.add_all(metric_rows)
        destination = artifact_root / monitoring_type.replace("_", "-") / identifier
        manifest = write_monitoring_report(
            destination, summary, [_metric_payload(metric) for metric in metrics], alerts
        )
        row.status = (
            RunStatus.COMPLETED_WITH_WARNINGS.value
            if overall != "healthy"
            else RunStatus.COMPLETED.value
        )
        row.summary = summary
        row.artifact_path = str(destination)
        row.artifact_checksum = manifest["manifest_checksum"]
        row.completed_at = datetime.now(UTC)
        await repository.commit()
        record_operation("monitoring_run", row.status)
        return row
    except Exception as error:
        await repository.rollback()
        persisted = await repository.get_run(identifier)
        if persisted:
            persisted.status = RunStatus.FAILED.value
            persisted.error_message = str(error)[:2000]
            persisted.completed_at = datetime.now(UTC)
            await repository.commit()
        record_operation("monitoring_run", "failed")
        raise


def _calculate_metrics(
    monitoring_type: str, data: dict[str, Any], configuration: dict[str, Any]
) -> list[MetricResult]:
    events, requests, impressions, promotions = (
        data["events"],
        data["requests"],
        data["impressions"],
        data["promotions"],
    )
    sample = int(data["event_count"] + data["rejection_count"])
    values: dict[str, tuple[float | None, int]] = {
        "event_volume": (float(data["event_count"]), data["event_count"]),
        "users_observed": (float(len({item.user_id for item in events})), len(events)),
        "items_observed": (
            float(len({item.item_id for item in events if item.item_id is not None})),
            len(events),
        ),
        "rejection_rate": (data["rejection_count"] / sample if sample else 0.0, sample),
        "unknown_item_rate": (
            sum("item" in item.reason and "exist" in item.reason for item in data["rejections"])
            / sample
            if sample
            else 0.0,
            sample,
        ),
        "duplicate_rate": (
            sum("duplicate" in item.reason.lower() for item in data["rejections"]) / sample
            if sample
            else 0.0,
            sample,
        ),
        "missing_user_id_rate": (
            sum(
                "user" in item.reason.lower() and "missing" in item.reason.lower()
                for item in data["rejections"]
            )
            / sample
            if sample
            else 0.0,
            sample,
        ),
        "missing_item_id_rate": (
            sum(
                "item" in item.reason.lower() and "missing" in item.reason.lower()
                for item in data["rejections"]
            )
            / sample
            if sample
            else 0.0,
            sample,
        ),
        "missing_timestamp_rate": (
            sum(
                "timestamp" in item.reason.lower() and "missing" in item.reason.lower()
                for item in data["rejections"]
            )
            / sample
            if sample
            else 0.0,
            sample,
        ),
        "invalid_event_type_rate": (
            sum(
                "event type" in item.reason.lower() or "event_type" in item.reason.lower()
                for item in data["rejections"]
            )
            / sample
            if sample
            else 0.0,
            sample,
        ),
        "negative_value_rate": (
            sum("negative" in item.reason.lower() for item in data["rejections"]) / sample
            if sample
            else 0.0,
            sample,
        ),
        "future_timestamp_rate": (
            sum("future" in item.reason for item in data["rejections"]) / sample if sample else 0.0,
            sample,
        ),
        "request_count": (float(data["request_count"]), data["request_count"]),
        "error_rate": (
            sum(item.status != "completed" for item in requests) / len(requests)
            if requests
            else 0.0,
            len(requests),
        ),
        "empty_recommendation_rate": (
            sum(item.returned_count == 0 for item in requests) / len(requests) if requests else 0.0,
            len(requests),
        ),
        "fallback_rate": (
            sum(item.fallback_reason is not None for item in requests) / len(requests)
            if requests
            else 0.0,
            len(requests),
        ),
        "cache_hit_rate": (
            sum(item.cache_status == "hit" for item in requests) / len(requests)
            if requests
            else 0.0,
            len(requests),
        ),
        "item_concentration": (
            concentration(item.item_id for item in impressions),
            len(impressions),
        ),
        "catalog_coverage_count": (
            float(len({item.item_id for item in impressions})),
            len(impressions),
        ),
        "promotion_offer_rate": (
            sum(item.offered for item in promotions) / len(promotions) if promotions else 0.0,
            len(promotions),
        ),
        "attribution_count": (float(data["attribution_count"]), data["attribution_count"]),
        "average_candidate_count": (
            sum(item.candidate_count for item in requests) / len(requests) if requests else 0.0,
            len(requests),
        ),
        "average_returned_count": (
            sum(item.returned_count for item in requests) / len(requests) if requests else 0.0,
            len(requests),
        ),
        "ranking_score_mean": (
            sum(item.score for item in impressions) / len(impressions) if impressions else None,
            len(impressions),
        ),
        "expected_promotion_cost": (
            sum(float(item.expected_cost or 0) for item in promotions),
            len(promotions),
        ),
        "expected_incremental_profit": (
            sum(float(item.expected_incremental_profit or 0) for item in promotions),
            len(promotions),
        ),
        "predicted_uplift_mean": (
            sum(float(item.estimated_uplift or 0) for item in promotions) / len(promotions)
            if promotions
            else None,
            len(promotions),
        ),
    }
    for name, value in percentiles([item.latency_ms for item in requests]).items():
        values[f"recommendation_latency_{name}_ms"] = (value, len(requests))
    event_types = Counter(item.event_type for item in events)
    for event_type, count in sorted(event_types.items()):
        values[f"event_type.{event_type}"] = (float(count), len(events))
    retrieval_sources = Counter(
        source for impression in impressions for source in impression.retrieval_sources
    )
    for source, count in sorted(retrieval_sources.items()):
        values[f"retrieval_source.{source}"] = (float(count), len(impressions))
    variant_requests = Counter(item.variant_id or "unassigned" for item in requests)
    for variant, count in sorted(variant_requests.items()):
        values[f"variant_requests.{variant}"] = (float(count), len(requests))
    rules = {item["metric"]: ThresholdRule(**item) for item in configuration.get("rules", [])}
    return [
        evaluate_rule(value, size, rules[name])
        if name in rules
        else MetricResult(name, value, "healthy", sample_size=size)
        for name, (value, size) in sorted(values.items())
    ]


async def _persist_alerts(
    repository: MonitoringRepository,
    run: MonitoringRun,
    metrics: list[MetricResult],
    *,
    healthy_checks_required: int,
) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    now = datetime.now(UTC)
    for existing in await repository.list_alerts():
        if (
            existing.status == AlertStatus.SUPPRESSED.value
            and existing.suppression_expires_at
            and existing.suppression_expires_at <= now
        ):
            existing.status = str(existing.metadata_.get("pre_suppression_status", "open"))
            existing.metadata_ = {**existing.metadata_, "suppression_expired_at": now.isoformat()}
    active_keys: set[str] = set()
    for metric in metrics:
        if not should_alert(metric):
            continue
        key = alert_key(
            run.monitoring_type,
            metric,
            run.model_version_id or run.policy_version_id or run.experiment_id or "global",
        )
        active_keys.add(key)
        alert = await repository.current_alert(key)
        if alert:
            alert.last_detected_at = now
            alert.monitoring_run_id = run.monitoring_run_id
            alert.observed_value = metric.value
            alert.metadata_ = {**alert.metadata_, "consecutive_healthy_checks": 0}
        else:
            alert = Alert(
                alert_id=_identifier("alert", [key, now.isoformat()]),
                monitoring_run_id=run.monitoring_run_id,
                deduplication_key=key,
                alert_type=run.monitoring_type,
                severity=metric.severity,
                status=AlertStatus.OPEN.value,
                title=f"{metric.name} breached {metric.threshold}",
                description="Monitoring threshold breached; inspect the checksummed report.",
                metric_name=metric.name,
                observed_value=metric.value,
                threshold=metric.threshold,
                model_version_id=run.model_version_id,
                policy_version_id=run.policy_version_id,
                experiment_id=run.experiment_id,
                first_detected_at=now,
                last_detected_at=now,
                metadata_={
                    "sample_size": metric.sample_size,
                    "consecutive_healthy_checks": 0,
                    **metric.metadata,
                },
            )
            await repository.add_alert(alert)
        payloads.append(
            {
                "alert_id": alert.alert_id,
                "metric": metric.name,
                "severity": metric.severity,
                "status": alert.status,
                "delivery_suppressed": alert.status == AlertStatus.SUPPRESSED.value,
            }
        )
    for alert in await repository.list_alerts():
        if (
            alert.alert_type != run.monitoring_type
            or alert.status
            not in {
                AlertStatus.OPEN.value,
                AlertStatus.ACKNOWLEDGED.value,
                AlertStatus.SUPPRESSED.value,
            }
            or alert.deduplication_key in active_keys
        ):
            continue
        subject_matches = (
            alert.model_version_id == run.model_version_id
            and alert.policy_version_id == run.policy_version_id
            and alert.experiment_id == run.experiment_id
        )
        if not subject_matches:
            continue
        checks = int(alert.metadata_.get("consecutive_healthy_checks", 0)) + 1
        alert.metadata_ = {**alert.metadata_, "consecutive_healthy_checks": checks}
        if checks >= healthy_checks_required:
            alert.status = AlertStatus.RESOLVED.value
            alert.resolved_at = now
    return payloads


def replay_is_stalled(
    status: str, checkpoint_at: datetime | None, *, now: datetime, threshold: timedelta
) -> bool:
    return status == "running" and checkpoint_at is not None and now - checkpoint_at > threshold

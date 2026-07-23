"""Alert condition and lifecycle helpers."""

from datetime import UTC, datetime
from hashlib import sha256

from nudgeiq.monitoring.schemas import MetricResult


def alert_key(monitoring_type: str, metric: MetricResult, subject: str = "global") -> str:
    return sha256(
        f"{monitoring_type}:{metric.name}:{metric.segment}:{subject}".encode()
    ).hexdigest()[:32]


def should_alert(metric: MetricResult) -> bool:
    return metric.status in {"breach", "warning", "critical"} and metric.severity in {
        "warning",
        "critical",
    }


def resolve_after_healthy(
    current_status: str, consecutive_healthy_checks: int, required: int = 2
) -> str:
    if current_status in {"open", "acknowledged"} and consecutive_healthy_checks >= required:
        return "resolved"
    return current_status


def utc_now() -> datetime:
    return datetime.now(UTC)

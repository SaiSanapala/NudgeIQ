"""Typed monitoring windows, thresholds, and results."""

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal


@dataclass(frozen=True)
class MonitoringWindow:
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.start.tzinfo is None or self.end.tzinfo is None or self.end <= self.start:
            raise ValueError("monitoring windows require aware timestamps and end > start")

    @classmethod
    def trailing(cls, duration: str, *, end: datetime | None = None) -> "MonitoringWindow":
        units = {"h": 3600, "d": 86400, "m": 60}
        if len(duration) < 2 or duration[-1] not in units:
            raise ValueError("window must use a positive duration such as 24h or 7d")
        try:
            amount = int(duration[:-1])
        except ValueError as error:
            raise ValueError("window must use a positive duration such as 24h or 7d") from error
        if amount <= 0:
            raise ValueError("window duration must be positive")
        resolved_end = end or datetime.now(UTC)
        return cls(resolved_end - timedelta(seconds=amount * units[duration[-1]]), resolved_end)


@dataclass(frozen=True)
class ThresholdRule:
    metric: str
    threshold: float
    comparison: Literal["max", "min", "absolute_change_max"]
    severity: Literal["info", "warning", "critical"] = "warning"
    minimum_sample_size: int = 1
    enabled: bool = True
    response_recommendation: str = "inspect the monitoring report"


@dataclass(frozen=True)
class MetricResult:
    name: str
    value: float | None
    status: str
    severity: str = "info"
    threshold: float | None = None
    sample_size: int = 0
    segment: str = "all"
    metadata: dict[str, Any] = field(default_factory=dict)


def evaluate_rule(value: float | None, sample_size: int, rule: ThresholdRule) -> MetricResult:
    if not rule.enabled:
        return MetricResult(rule.metric, value, "disabled", sample_size=sample_size)
    if value is None or sample_size < rule.minimum_sample_size:
        return MetricResult(
            rule.metric,
            value,
            "insufficient_data",
            threshold=rule.threshold,
            sample_size=sample_size,
        )
    breached = value > rule.threshold if rule.comparison != "min" else value < rule.threshold
    return MetricResult(
        rule.metric,
        value,
        "breach" if breached else "healthy",
        rule.severity if breached else "info",
        rule.threshold,
        sample_size,
        metadata={"recommended_action": rule.response_recommendation},
    )

"""Deterministic parsing and local acceptance checks for sustained Locust evidence."""

import csv
from pathlib import Path
from typing import Any


def parse_locust_stats(path: Path) -> dict[str, float]:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    aggregate = next((row for row in rows if row.get("Name") == "Aggregated"), None)
    if aggregate is None:
        raise ValueError("Locust stats do not contain an Aggregated row")
    requests = int(aggregate["Request Count"])
    failures = int(aggregate["Failure Count"])
    return {
        "request_count": float(requests),
        "failure_count": float(failures),
        "error_rate": failures / requests if requests else 0.0,
        "requests_per_second": float(aggregate["Requests/s"]),
        "p50_latency_ms": float(aggregate["50%"]),
        "p95_latency_ms": float(aggregate["95%"]),
        "p99_latency_ms": float(aggregate["99%"]),
    }


def evaluate_load_acceptance(
    metrics: dict[str, float], resources: dict[str, Any], configuration: dict[str, Any]
) -> dict[str, Any]:
    pool_timeouts = resources.get("database_pool_timeout_count")
    checks = {
        "p95_latency": metrics["p95_latency_ms"] <= float(configuration["p95_latency_ms_max"]),
        "unexpected_failure_rate": metrics["error_rate"]
        <= float(configuration["unexpected_failure_rate_max"]),
        "database_pool_timeouts": (
            None
            if pool_timeouts is None
            else int(pool_timeouts) <= int(configuration["pool_timeout_count_max"])
        ),
        "readiness": (
            resources.get("readiness_status") == "healthy"
            if configuration.get("readiness_must_remain_healthy", True)
            else True
        ),
    }
    return {
        "passed": all(value is True for value in checks.values() if value is not None),
        "complete_evidence": all(value is not None for value in checks.values()),
        "checks": checks,
        "capacity_certification": False,
        "limitations": [
            "local sustained-load evidence is not production capacity certification",
            *resources.get("unavailable_metrics", []),
        ],
    }

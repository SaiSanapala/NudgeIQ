"""Low-cardinality Prometheus instrumentation that never blocks serving."""

import logging
import time
from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

logger = logging.getLogger(__name__)

HTTP_REQUESTS = Counter(
    "nudgeiq_http_requests_total", "HTTP requests", ("endpoint", "method", "status_class")
)
HTTP_LATENCY = Histogram(
    "nudgeiq_http_request_duration_seconds",
    "HTTP request latency",
    ("endpoint", "method"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
OPERATIONS = Counter(
    "nudgeiq_operations_total", "Stable application operations", ("operation", "status")
)
ARTIFACT_LOADS = Counter("nudgeiq_artifact_loads_total", "Artifact loads", ("family", "status"))
ARTIFACT_LATENCY = Histogram(
    "nudgeiq_artifact_load_duration_seconds", "Artifact verification/load latency", ("family",)
)
OPTIONAL_DEPENDENCY_UP = Gauge(
    "nudgeiq_optional_dependency_up", "Optional dependency health", ("dependency",)
)


def endpoint_label(request: Request) -> str:
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    return str(path or "unmatched")


async def instrument_http(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    started = time.perf_counter()
    response: Response | None = None
    try:
        response = await call_next(request)
        return response
    finally:
        try:
            endpoint = endpoint_label(request)
            status_code = response.status_code if response else 500
            HTTP_REQUESTS.labels(endpoint, request.method, f"{status_code // 100}xx").inc()
            HTTP_LATENCY.labels(endpoint, request.method).observe(time.perf_counter() - started)
        except Exception:
            logger.exception("metrics collection failed")


def metrics_response() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def record_operation(operation: str, status: str = "completed") -> None:
    try:
        OPERATIONS.labels(operation, status).inc()
    except Exception:
        logger.exception("operation metric failed", extra={"operation": operation})

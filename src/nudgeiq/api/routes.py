"""Operational HTTP endpoints."""

import asyncpg  # type: ignore[import-untyped]
from fastapi import APIRouter, Request, Response, status
from redis.exceptions import RedisError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from nudgeiq import __version__
from nudgeiq.api.schemas import (
    DependencyCheck,
    HealthResponse,
    ReadinessResponse,
    VersionResponse,
)
from nudgeiq.cache.client import RedisClient
from nudgeiq.database.session import Database
from nudgeiq.monitoring.prometheus import metrics_response

router = APIRouter(tags=["operations"])


@router.get("/version", response_model=VersionResponse)
async def version(request: Request) -> VersionResponse:
    """Return the release identity and non-secret runtime mode."""
    settings = request.app.state.settings
    return VersionResponse(
        name=settings.app_name,
        version=__version__,
        environment=settings.environment,
        demo_mode=settings.demo_mode,
    )


@router.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    """Expose low-cardinality Prometheus-compatible process metrics."""
    return metrics_response()


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Report API process liveness without checking external dependencies."""
    return HealthResponse(status="ok", service=request.app.state.settings.app_name)


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessResponse}},
)
async def ready(request: Request) -> ReadinessResponse | Response:
    """Report whether PostgreSQL and Redis can serve traffic."""
    checks: dict[str, DependencyCheck] = {}
    database: Database = request.app.state.database
    redis_client: RedisClient = request.app.state.redis

    try:
        async with database.session_factory() as session:
            await session.execute(text("SELECT 1"))
        checks["postgres"] = DependencyCheck(status="ok")
    except (SQLAlchemyError, asyncpg.PostgresError, OSError):
        checks["postgres"] = DependencyCheck(
            status="unavailable", detail="PostgreSQL is unreachable"
        )

    try:
        await redis_client.client.ping()
        checks["redis"] = DependencyCheck(status="ok")
    except RedisError:
        checks["redis"] = DependencyCheck(status="unavailable", detail="Redis is unreachable")

    if all(check.status == "ok" for check in checks.values()):
        return ReadinessResponse(status="ready", checks=checks)

    # FastAPI applies this status while retaining the response schema.
    response = ReadinessResponse(status="not_ready", checks=checks)
    return Response(
        content=response.model_dump_json(),
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        media_type="application/json",
    )

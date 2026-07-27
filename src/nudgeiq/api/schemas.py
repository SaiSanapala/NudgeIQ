"""Response schemas for operational endpoints."""

from typing import Literal

from pydantic import BaseModel


class DependencyCheck(BaseModel):
    """The result of checking one required dependency."""

    status: Literal["ok", "unavailable"]
    detail: str | None = None


class HealthResponse(BaseModel):
    """Liveness endpoint response."""

    status: Literal["ok"]
    service: str


class ReadinessResponse(BaseModel):
    """Readiness endpoint response."""

    status: Literal["ready", "not_ready"]
    checks: dict[str, DependencyCheck]


class VersionResponse(BaseModel):
    """Build identity exposed without revealing environment secrets."""

    name: str
    version: str
    environment: str
    demo_mode: bool

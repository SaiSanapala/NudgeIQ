"""Tests for API liveness and readiness endpoints."""

from contextlib import asynccontextmanager
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from nudgeiq.main import create_app
from nudgeiq.settings import Settings


def _settings() -> Settings:
    return Settings(postgres_password="not-a-real-secret")


def test_health_reports_running_process() -> None:
    with TestClient(create_app(_settings())) as client:
        response = client.get("/health", headers={"X-Request-ID": "test-request"})

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "NudgeIQ"}
    assert response.headers["x-request-id"] == "test-request"


def test_ready_reports_unavailable_dependencies() -> None:
    app = create_app(_settings())
    with TestClient(app) as client:

        class UnavailableSession:
            async def execute(self, statement: Any) -> None:
                raise SQLAlchemyError("database offline")

        class SessionFactory:
            @asynccontextmanager
            async def __call__(self) -> Any:
                yield UnavailableSession()

        class UnavailableRedis:
            async def ping(self) -> None:
                from redis.exceptions import ConnectionError

                raise ConnectionError("redis offline")

            async def aclose(self) -> None:
                return None

        app.state.database.session_factory = SessionFactory()
        app.state.redis.client = UnavailableRedis()
        response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert response.json()["checks"]["postgres"]["status"] == "unavailable"
    assert response.json()["checks"]["redis"]["status"] == "unavailable"

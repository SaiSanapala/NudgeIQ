"""Focused contracts for the portfolio dashboard compatibility layer."""

from fastapi.testclient import TestClient

from nudgeiq import __version__
from nudgeiq.api.dashboard_routes import _page
from nudgeiq.main import create_app
from nudgeiq.settings import Settings


def test_version_endpoint_reports_central_release_identity() -> None:
    settings = Settings(
        postgres_password="not-a-real-secret",
        environment="test",
        demo_mode=True,
    )
    with TestClient(create_app(settings)) as client:
        response = client.get("/version")
    assert response.status_code == 200
    assert response.json() == {
        "name": "NudgeIQ",
        "version": __version__,
        "environment": "test",
        "demo_mode": True,
    }


def test_dashboard_page_bounds_are_deterministic() -> None:
    assert _page(1, 20) == (0, 20)
    assert _page(3, 25) == (50, 25)

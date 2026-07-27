"""Docker-backed Milestone 9 demo and dashboard contracts."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nudgeiq.demo.cli import setup_demo, verify_demo
from nudgeiq.main import create_app
from nudgeiq.settings import Settings


@pytest.mark.integration
async def test_demo_setup_is_idempotent_and_dashboard_reads_real_records(
    service_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    first = await setup_demo(service_settings)
    second = await setup_demo(service_settings)
    verified = await verify_demo(service_settings)

    assert first["status"] == second["status"] == verified["status"] == "ready"
    assert first["dataset_version_id"] == second["dataset_version_id"]
    assert first["recommendation_request_id"] == second["recommendation_request_id"]
    assert first["shadow_deployment_id"] == second["shadow_deployment_id"]
    assert first["evidence_type"] == "synthetic_fixture"

    with TestClient(create_app(service_settings)) as client:
        version = client.get("/version")
        overview = client.get("/dashboard/overview")
        users = client.get("/dashboard/users?page_size=5")
        catalog = client.get("/dashboard/catalog?page_size=5")
        recommendation = client.get(
            f"/dashboard/recommendations/{first['recommendation_request_id']}"
        )

    assert version.status_code == 200
    assert version.json()["version"] == "1.0.0-rc1"
    assert overview.status_code == 200
    assert overview.json()["certification"] == "not_production_certified"
    assert users.status_code == 200 and users.json()["items"]
    assert catalog.status_code == 200 and catalog.json()["items"]
    assert recommendation.status_code == 200
    assert recommendation.json()["request"]["status"] == "completed"
    assert recommendation.json()["impressions"]
    assert all(
        item["score_is_probability"] is False for item in recommendation.json()["impressions"]
    )

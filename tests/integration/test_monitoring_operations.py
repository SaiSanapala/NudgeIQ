"""Docker-backed Milestone 8 monitoring and operational integration."""

import subprocess
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import mlflow
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text

from nudgeiq.database.session import Database
from nudgeiq.main import create_app
from nudgeiq.models.data import DatasetVersion, EventType, SplitName
from nudgeiq.models.operations import AlertStatus, RunStatus
from nudgeiq.models.recommendation import ModelVersion, TrainingStatus
from nudgeiq.monitoring.reports import verify_monitoring_report
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.monitoring.schemas import MonitoringWindow
from nudgeiq.monitoring.service import run_monitoring
from nudgeiq.pipelines.flows import monitoring_flow
from nudgeiq.pipelines.mlflow_tracking import safe_track, track_artifact_manifest
from nudgeiq.pipelines.service import (
    approve_promotion,
    evaluate_model_promotion,
    evaluate_shadow,
    record_pipeline_run,
    rollback_promotion,
)
from nudgeiq.recommendation.artifacts import save_model
from nudgeiq.recommendation.popularity import PopularityRecommender
from nudgeiq.recommendation.schemas import TrainingEvent
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.settings import Settings


@pytest.mark.integration
async def test_monitoring_persistence_alert_lifecycle_and_safe_rerun(
    service_settings: Settings, tmp_path: Path
) -> None:
    migration = subprocess.run(
        ["alembic", "upgrade", "head"], check=False, capture_output=True, text=True
    )
    assert migration.returncode == 0, migration.stderr
    database = Database(service_settings.database_url)
    try:
        async with database.session_factory() as session:
            repository = MonitoringRepository(session)
            configuration = {
                "rules": [
                    {
                        "metric": "event_volume",
                        "threshold": 1,
                        "comparison": "min",
                        "severity": "warning",
                        "minimum_sample_size": 0,
                        "enabled": True,
                        "response_recommendation": "check ingestion",
                    }
                ]
            }
            window = MonitoringWindow(
                datetime(2000, 1, 1, tzinfo=UTC), datetime(2000, 1, 2, tzinfo=UTC)
            )
            first = await run_monitoring(
                repository,
                monitoring_type="data_quality",
                window=window,
                configuration=configuration,
                artifact_root=tmp_path / "monitoring",
            )
            second = await run_monitoring(
                repository,
                monitoring_type="data_quality",
                window=window,
                configuration=configuration,
                artifact_root=tmp_path / "monitoring",
            )
            assert first.monitoring_run_id == second.monitoring_run_id
            assert first.status == RunStatus.COMPLETED_WITH_WARNINGS.value
            assert verify_monitoring_report(Path(first.artifact_path or ""))[
                "manifest_checksum"
            ] == (first.artifact_checksum)
            alerts = await repository.list_alerts()
            alert = next(
                item for item in alerts if item.monitoring_run_id == first.monitoring_run_id
            )
            assert alert.status == AlertStatus.OPEN.value
            alert.status, alert.acknowledged_at = AlertStatus.ACKNOWLEDGED.value, datetime.now(UTC)
            await repository.commit()
            assert (
                await repository.get_alert(alert.alert_id)
            ).status == AlertStatus.ACKNOWLEDGED.value  # type: ignore[union-attr]
            alert_id = alert.alert_id
        with TestClient(create_app(service_settings)) as client:
            suppressed = client.post(
                f"/alerts/{alert_id}/suppress",
                json={
                    "suppressed_by": "integration-operator",
                    "reason": "controlled maintenance",
                    "expires_in_seconds": 300,
                },
            )
            assert suppressed.status_code == 200
            assert suppressed.json()["status"] == AlertStatus.SUPPRESSED.value
        async with database.session_factory() as session:
            repository = MonitoringRepository(session)
            follow_up = await run_monitoring(
                repository,
                monitoring_type="data_quality",
                window=MonitoringWindow(
                    datetime(2000, 1, 2, tzinfo=UTC),
                    datetime(2000, 1, 3, tzinfo=UTC),
                ),
                configuration=configuration,
                artifact_root=tmp_path / "monitoring",
            )
            assert follow_up.summary["alerts"][0]["delivery_suppressed"] is True
            current = await repository.get_alert(alert_id)
            assert current and current.status == AlertStatus.SUPPRESSED.value
        with TestClient(create_app(service_settings)) as client:
            unsuppressed = client.post(f"/alerts/{alert_id}/unsuppress")
            assert unsuppressed.status_code == 200
            assert unsuppressed.json()["status"] == AlertStatus.ACKNOWLEDGED.value
            resolved = client.post(f"/alerts/{alert_id}/resolve")
            assert resolved.status_code == 200
            assert resolved.json()["status"] == AlertStatus.RESOLVED.value
        async with database.session_factory() as session:
            final = await MonitoringRepository(session).get_alert(alert_id)
            assert final and final.resolved_at
            assert final.suppressed_by == "integration-operator"
            assert final.suppression_reason == "controlled maintenance"
            assert "unsuppressed_at" in final.metadata_
    finally:
        await database.dispose()


@pytest.mark.integration
async def test_pipeline_shadow_api_and_metrics(service_settings: Settings, tmp_path: Path) -> None:
    database = Database(service_settings.database_url)
    token = str(uuid.uuid4())
    try:
        async with database.session_factory() as session:
            repository = MonitoringRepository(session)
            pipeline = await record_pipeline_run(
                repository,
                name=f"monitor-{token}",
                trigger="manual",
                configuration={"window": "1h"},
            )
            assert pipeline.status == RunStatus.PENDING.value
            shadow = await evaluate_shadow(
                repository,
                request_id=token,
                active_model_version="active-v1",
                shadow_model_version="shadow-v2",
                active_items=["a", "b", "c"],
                shadow_items=["a", "c", "d"],
                artifact_root=tmp_path / "shadow",
            )
            assert shadow.status == "completed"
            assert shadow.metrics["candidate_overlap"] == pytest.approx(0.5)
            assert shadow.artifact_checksum is not None
            failed = await evaluate_shadow(
                repository,
                request_id=token,
                active_model_version="active-v1",
                shadow_model_version="broken-v3",
                active_items=["a"],
                shadow_items=[],
                error="controlled shadow failure",
                artifact_root=tmp_path / "shadow",
            )
            assert failed.status == "failed"

        app = create_app(
            service_settings.model_copy(update={"shadow_artifact_root": str(tmp_path / "shadow")})
        )
        with TestClient(app) as client:
            assert client.get("/metrics").status_code == 200
            assert "nudgeiq_http_requests_total" in client.get("/metrics").text
            pipelines = client.get("/pipelines/runs")
            assert pipelines.status_code == 200
            assert any(
                item["pipeline_run_id"] == pipeline.pipeline_run_id for item in pipelines.json()
            )
            shadows = client.get("/shadow-runs")
            assert shadows.status_code == 200
            assert any(item["shadow_run_id"] == shadow.shadow_run_id for item in shadows.json())
            readiness = client.get("/production-readiness")
            assert readiness.status_code == 200
            assert readiness.json()["manual_promotion_required"] is True
    finally:
        await database.dispose()


@pytest.mark.integration
def test_optional_dependency_and_tracking_failures_degrade_safely(
    service_settings: Settings, tmp_path: Path
) -> None:
    degraded = service_settings.model_copy(
        update={
            "redis_port": 1,
            "prefect_api_url": "http://127.0.0.1:1/api",
            "mlflow_tracking_uri": "http://127.0.0.1:1",
        }
    )
    with TestClient(create_app(degraded)) as client:
        readiness = client.get("/ready")
        assert readiness.status_code == 503
        assert readiness.json()["checks"]["redis"]["status"] == "unavailable"
        production = client.get("/production-readiness")
        assert production.status_code == 200
        assert production.json()["status"] == "degraded"

    artifact = tmp_path / "untracked"
    artifact.mkdir()
    (artifact / "manifest.json").write_text("{}\n")
    result = safe_track(
        tracking_uri="http://127.0.0.1:1",
        experiment_name="unavailable",
        model_version_id="local-complete-v1",
        model_family="ranking",
        artifact_path=artifact,
        parameters={},
        metrics={},
        tags={},
    )
    assert result["status"] == "warning" and result["run_id"] is None


@pytest.mark.integration
async def test_manual_promotion_mlflow_and_rollback(
    service_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = Database(service_settings.database_url)
    token = uuid.uuid4().hex
    now = datetime.now(UTC)
    try:
        async with database.session_factory() as session:
            dataset = await session.scalar(select(DatasetVersion).limit(1))
            if dataset is None:
                dataset = DatasetVersion(
                    dataset_version_id=f"operations-{token[:20]}",
                    dataset_name="synthetic-operations",
                    source="generated integration fixture",
                    source_version="v1",
                    raw_checksum="0" * 64,
                    manifest_checksum="1" * 64,
                    minimum_event_timestamp=now - timedelta(days=1),
                    maximum_event_timestamp=now,
                    user_count=1,
                    item_count=2,
                    interaction_count=2,
                    event_type_counts={"view": 2},
                    configuration={"synthetic_fixture": True},
                )
                session.add(dataset)
                await session.flush()
            events = [
                TrainingEvent(
                    f"event-{token}-1",
                    "user-1",
                    "item-1",
                    EventType.VIEW,
                    now - timedelta(hours=2),
                    SplitName.TRAIN,
                ),
                TrainingEvent(
                    f"event-{token}-2",
                    "user-1",
                    "item-2",
                    EventType.CLICK,
                    now - timedelta(hours=1),
                    SplitName.TRAIN,
                ),
            ]
            incumbent_model = PopularityRecommender().fit(events, {"item-1", "item-2"}, now)
            candidate_model = PopularityRecommender(half_life_days=7).fit(
                events, {"item-1", "item-2"}, now
            )
            recommendation_repository = RecommendationRepository(session)
            for label, model in (("incumbent", incumbent_model), ("candidate", candidate_model)):
                path = tmp_path / label / model.model_version
                manifest = save_model(
                    model,
                    path,
                    {
                        "dataset_version_id": dataset.dataset_version_id,
                        "split_configuration": {"split": "train"},
                        "configuration": {"synthetic_fixture": True},
                    },
                )
                session.add(
                    ModelVersion(
                        model_version_id=model.model_version,
                        model_name=model.model_name,
                        model_type="popularity",
                        algorithm="weighted_popularity",
                        dataset_version_id=dataset.dataset_version_id,
                        split_configuration={"split": "train"},
                        artifact_path=str(path),
                        artifact_checksum=manifest["manifest_checksum"],
                        configuration={"synthetic_fixture": True},
                        training_started_at=now,
                        training_completed_at=now,
                        training_status=TrainingStatus.COMPLETED,
                        training_event_count=2,
                        training_user_count=1,
                        training_item_count=2,
                        schema_version="v1",
                        code_version="integration",
                    )
                )
            await session.commit()
            operations = MonitoringRepository(session)
            decision = await evaluate_model_promotion(
                operations,
                recommendation_repository,
                candidate_version=candidate_model.model_version,
                incumbent_version=incumbent_model.model_version,
                model_type="retrieval",
                candidate_metrics={"candidate_recall_at_100": 0.8},
                incumbent_metrics={"candidate_recall_at_100": 0.75},
                gate_configuration={"candidate_recall_at_100": {"mode": "min", "threshold": 0.7}},
                artifact_root=tmp_path / "promotion-decisions",
            )
            assert decision.decision == "promote" and decision.approved_at is None
            approved = await approve_promotion(
                operations,
                recommendation_repository,
                decision.promotion_decision_id,
                approved_by="integration-operator",
                mlflow_tracking_uri=service_settings.mlflow_tracking_uri,
            )
            assert approved.approved_at is not None
            assert approved.comparison_metrics["mlflow"]["status"] == "tracked"
            rollback = await rollback_promotion(
                operations,
                recommendation_repository,
                decision.promotion_decision_id,
                approved_by="integration-operator",
                mlflow_tracking_uri=service_settings.mlflow_tracking_uri,
            )
            assert rollback.approved_at is not None
            assert rollback.candidate_model_version_id == incumbent_model.model_version
            failure_decision = await evaluate_model_promotion(
                operations,
                recommendation_repository,
                candidate_version=candidate_model.model_version,
                incumbent_version=incumbent_model.model_version,
                model_type="retrieval",
                candidate_metrics={"candidate_recall_at_100": 0.81},
                incumbent_metrics={"candidate_recall_at_100": 0.75},
                gate_configuration={"candidate_recall_at_100": {"mode": "min", "threshold": 0.7}},
                artifact_root=tmp_path / "promotion-decisions",
            )
            await approve_promotion(
                operations,
                recommendation_repository,
                failure_decision.promotion_decision_id,
                approved_by="integration-operator",
                mlflow_tracking_uri=service_settings.mlflow_tracking_uri,
            )

            class BrokenReadiness:
                def recommend(self, user_id: str, limit: int) -> list[str]:
                    raise RuntimeError("controlled rollback smoke failure")

            monkeypatch.setattr(
                "nudgeiq.pipelines.service.load_model",
                lambda path: (
                    BrokenReadiness(),
                    {"manifest_checksum": incumbent_model.model_version},
                ),
            )
            incumbent_record = await recommendation_repository.get_model(
                incumbent_model.model_version
            )
            assert incumbent_record
            incumbent_record.artifact_checksum = incumbent_model.model_version
            await recommendation_repository.commit()
            with pytest.raises(RuntimeError, match="readiness"):
                await rollback_promotion(
                    operations,
                    recommendation_repository,
                    failure_decision.promotion_decision_id,
                    approved_by="integration-operator",
                    mlflow_tracking_uri=service_settings.mlflow_tracking_uri,
                )
            failed_rollbacks = [
                item
                for item in await operations.list_promotions()
                if item.comparison_metrics.get("rollback_of")
                == failure_decision.promotion_decision_id
            ]
            assert len(failed_rollbacks) == 1
            assert failed_rollbacks[0].decision == "reject"
            alerts = await operations.list_alerts()
            assert any(
                item.alert_type == "rollback_readiness"
                and item.severity == "critical"
                and item.status == AlertStatus.OPEN.value
                for item in alerts
            )
    finally:
        await database.dispose()


@pytest.mark.integration
def test_prefect_flow_and_mlflow_tracking(
    service_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PREFECT_API_URL", service_settings.prefect_api_url)
    result = monitoring_flow(["system", "--window", "1h"])
    assert result["returncode"] == 0
    assert "monitoring_run_id" in result["stdout"]
    all_result = monitoring_flow(["run-all", "--window", "1h"])
    assert all_result["returncode"] == 0
    assert all(
        monitoring_type in all_result["stdout"]
        for monitoring_type in ("system", "data_quality", "recommendations")
    )

    model_artifact = tmp_path / "model"
    model_artifact.mkdir()
    (model_artifact / "manifest.json").write_text('{"artifact_schema_version":"test-v1"}\n')
    tracking = track_artifact_manifest(
        tracking_uri=service_settings.mlflow_tracking_uri,
        experiment_name="nudgeiq-integration",
        model_version_id="model-integration-v1",
        model_family="ranking",
        artifact_path=model_artifact,
        parameters={"dataset_version": "synthetic"},
        metrics={"ndcg_at_10": 0.25},
        tags={"measurement_source": "synthetic_fixture"},
    )
    assert tracking["status"] == "tracked"
    run = mlflow.get_run(tracking["run_id"])
    assert run.data.tags["nudgeiq_model_version"] == "model-integration-v1"


@pytest.mark.integration
async def test_milestone_eight_migration_round_trip(service_settings: Settings) -> None:
    downgrade = subprocess.run(
        ["alembic", "downgrade", "20260722_0009"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert downgrade.returncode == 0, downgrade.stderr
    database = Database(service_settings.database_url)
    try:
        async with database.engine.connect() as connection:
            assert (
                await connection.scalar(text("SELECT to_regclass('public.monitoring_runs')"))
                is None
            )
    finally:
        await database.dispose()
    upgrade = subprocess.run(
        ["alembic", "upgrade", "head"], check=False, capture_output=True, text=True
    )
    assert upgrade.returncode == 0, upgrade.stderr

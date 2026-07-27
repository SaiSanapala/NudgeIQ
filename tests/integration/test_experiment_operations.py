"""Docker-backed Milestone 7 assignment, serving, attribution, analysis, and replay."""

import argparse
import subprocess
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nudgeiq.data.fixtures import synthetic_retailrocket_rows
from nudgeiq.data.pipeline import dataset_version_id, manifest_checksum, process_interaction_rows
from nudgeiq.data.splitting import global_temporal_split
from nudgeiq.database.session import Database
from nudgeiq.experiments import cli as experiment_cli
from nudgeiq.experiments.replay import create_replay_run, execute_replay
from nudgeiq.experiments.schemas import (
    ExperimentConfiguration,
    OnlineEventPayload,
    ReplayConfiguration,
    VariantConfiguration,
)
from nudgeiq.experiments.service import (
    analyze_experiment,
    assign_user,
    create_experiment,
    ingest_event,
    serve_recommendations,
    transition_experiment,
)
from nudgeiq.main import create_app
from nudgeiq.models.experiments import ExperimentStatus, ReplayStatus
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.monitoring.schemas import MonitoringWindow
from nudgeiq.monitoring.service import run_monitoring
from nudgeiq.recommendation.schemas import EligibilityPolicy
from nudgeiq.recommendation.service import train_from_persisted_split
from nudgeiq.replay import cli as replay_cli
from nudgeiq.repositories.data import DataRepository
from nudgeiq.repositories.experiments import ExperimentRepository
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.retrieval.service import create_retrieval_configuration
from nudgeiq.settings import Settings
from nudgeiq.uplift.model import UpliftModelConfiguration
from nudgeiq.uplift.policy import PolicyConfiguration
from nudgeiq.uplift.schemas import PromotionConfiguration
from nudgeiq.uplift.service import (
    build_targeting_policy,
    build_uplift_dataset,
    train_uplift_model,
)


@pytest.mark.integration
async def test_experiment_serving_event_attribution_and_replay(
    service_settings: Settings, tmp_path: Path
) -> None:
    migration = subprocess.run(
        ["alembic", "upgrade", "head"], check=False, capture_output=True, text=True
    )
    assert migration.returncode == 0, migration.stderr
    processed = process_interaction_rows(synthetic_retailrocket_rows())
    ingest_configuration = {"source_format": "retailrocket_events_csv", "synthetic_fixture": True}
    version = dataset_version_id(
        "retailrocket", "synthetic", "synthetic-fixture-v1", ingest_configuration
    )
    database = Database(service_settings.database_url)
    unique = str(uuid.uuid4())
    try:
        async with database.session_factory.begin() as session:
            data_repository = DataRepository(session)
            await data_repository.persist_processed_dataset(
                processed,
                version,
                "retailrocket",
                "synthetic",
                "synthetic-fixture-v1",
                manifest_checksum(processed, ingest_configuration),
                ingest_configuration,
                unique,
                processed.interactions[0].ingested_at,
                0,
            )
            await data_repository.persist_splits(
                version, global_temporal_split(processed.interactions)
            )
        async with database.session_factory() as session:
            recommendations = RecommendationRepository(session)
            model = await train_from_persisted_split(
                recommendations,
                kind="popularity",
                dataset_version_id=version,
                configuration={},
                artifact_root=tmp_path / "models",
                code_version=f"experiment-{unique}",
            )
            retrieval = await create_retrieval_configuration(
                recommendations,
                name=f"experiment-{unique}",
                dataset_version_id=version,
                source_model_versions={"popularity": model.model_version_id},
                budgets={"popularity": 20},
                artifact_root=tmp_path / "retrieval",
                eligibility=EligibilityPolicy(exclude_purchased=False),
            )
            uplift_dataset = await build_uplift_dataset(
                recommendations,
                dataset_version_id=version,
                promotion=PromotionConfiguration(
                    promotion_id=f"experiment-{unique}", random_seed=73
                ),
                artifact_root=tmp_path / "uplift-datasets",
            )
            uplift_model = await train_uplift_model(
                recommendations,
                uplift_dataset_version_id=uplift_dataset.uplift_dataset_version_id,
                approach="two_model",
                configuration=UpliftModelConfiguration(n_estimators=10, max_depth=2),
                artifact_root=tmp_path / "uplift-models",
            )
            policy = await build_targeting_policy(
                recommendations,
                model_version_id=uplift_model.model_version_id,
                configuration=PolicyConfiguration(
                    "profit", maximum_target_fraction=1.0, maximum_budget=1000
                ),
                artifact_root=tmp_path / "policies",
            )
            experiments = ExperimentRepository(session)
            record = await create_experiment(
                experiments,
                recommendations,
                ExperimentConfiguration(
                    name=f"integration-{unique}",
                    assignment_salt=unique,
                    primary_metric="conversion_rate",
                    guardrails={
                        "api_error_rate": {
                            "operator": "max",
                            "threshold": 0.05,
                            "critical": True,
                        }
                    },
                    variants=[
                        VariantConfiguration(
                            name="control",
                            allocation_basis_points=1000,
                            is_control=True,
                            retrieval_configuration_id=retrieval.retrieval_configuration_id,
                        ),
                        VariantConfiguration(
                            name="ranked-no-promotion",
                            allocation_basis_points=9000,
                            retrieval_configuration_id=retrieval.retrieval_configuration_id,
                            uplift_model_version_id=uplift_model.model_version_id,
                            targeting_policy_version_id=policy.targeting_policy_version_id,
                            promotion_enabled=True,
                        ),
                    ],
                ),
            )
            record = await transition_experiment(
                experiments, recommendations, record.experiment_id, ExperimentStatus.ACTIVE
            )
            assert record.status is ExperimentStatus.ACTIVE
            fallback_record = await create_experiment(
                experiments,
                recommendations,
                ExperimentConfiguration(
                    name=f"ineligible-fallback-{unique}",
                    assignment_salt=f"fallback-{unique}",
                    hypothesis="Ineligible users receive the control retrieval experience.",
                    source="integration-test",
                    metadata={"synthetic_fixture": True},
                    eligibility_rules={"minimum_history": 10_000},
                    variants=[
                        VariantConfiguration(
                            name="control",
                            allocation_basis_points=5000,
                            is_control=True,
                            retrieval_configuration_id=retrieval.retrieval_configuration_id,
                        ),
                        VariantConfiguration(
                            name="treatment",
                            allocation_basis_points=5000,
                            retrieval_configuration_id=retrieval.retrieval_configuration_id,
                        ),
                    ],
                ),
            )
            fallback_record = await transition_experiment(
                experiments,
                recommendations,
                fallback_record.experiment_id,
                ExperimentStatus.ACTIVE,
            )
            user_id = processed.users[0].user_id
            first_assignment = await assign_user(
                experiments, record.experiment_id, user_id, environment="development"
            )
            second_assignment = await assign_user(
                experiments, record.experiment_id, user_id, environment="development"
            )
            assert first_assignment.assignment_id == second_assignment.assignment_id
            served = await serve_recommendations(
                experiments,
                recommendations,
                experiment_id_value=record.experiment_id,
                user_id=user_id,
                limit=5,
                environment="development",
                context={"session_id": "integration-session"},
                idempotency_key=f"serve-{unique}",
            )
            repeated = await serve_recommendations(
                experiments,
                recommendations,
                experiment_id_value=record.experiment_id,
                user_id=user_id,
                limit=5,
                environment="development",
                context={"session_id": "integration-session"},
                idempotency_key=f"serve-{unique}",
            )
            assert repeated.request_id == served.request_id
            assert repeated.recommendations == served.recommendations
            with pytest.raises(ValueError, match="different request"):
                await serve_recommendations(
                    experiments,
                    recommendations,
                    experiment_id_value=record.experiment_id,
                    user_id=user_id,
                    limit=4,
                    environment="development",
                    idempotency_key=f"serve-{unique}",
                )
            assert served.recommendations
            persisted_impressions = await experiments.impressions_for_request(served.request_id)
            assert len(persisted_impressions) == len(served.recommendations)
            assert persisted_impressions[0].provenance["ranking_score_is_probability"] is False
            treatment_variant = next(
                item
                for item in await experiments.variants(record.experiment_id)
                if item.promotion_enabled
            )
            promotion_user = None
            for user in processed.users:
                candidate_assignment = await assign_user(
                    experiments,
                    record.experiment_id,
                    user.user_id,
                    environment="development",
                )
                if candidate_assignment.variant_id == treatment_variant.variant_id:
                    promotion_user = user.user_id
                    break
            assert promotion_user is not None
            promoted = await serve_recommendations(
                experiments,
                recommendations,
                experiment_id_value=record.experiment_id,
                user_id=promotion_user,
                limit=3,
                environment="development",
                idempotency_key=f"promotion-{unique}",
            )
            assert promoted.promotion["enabled"] is True
            assert promoted.promotion["uplift_model_version_id"] == uplift_model.model_version_id
            assert await experiments.promotion_for_request(promoted.request_id) is not None
            event_payload = OnlineEventPayload(
                event_id=f"click-{unique}",
                user_id=user_id,
                item_id=served.recommendations[0].item_id,
                event_type="click",
                timestamp=served.generated_at + timedelta(seconds=1),
                recommendation_request_id=served.request_id,
                impression_id=persisted_impressions[0].impression_id,
                experiment_id=served.experiment_id,
                variant_id=served.variant_id,
            )
            _, attribution, duplicate = await ingest_event(experiments, event_payload)
            assert not duplicate
            assert attribution and attribution.impression_id
            attributed_impression = await session.get(
                type(persisted_impressions[0]), attribution.impression_id
            )
            assert attributed_impression is not None
            assert attributed_impression.user_id == user_id
            assert attributed_impression.item_id == served.recommendations[0].item_id
            assert attributed_impression.displayed_at < event_payload.timestamp
            _, repeated_attribution, duplicate = await ingest_event(experiments, event_payload)
            assert duplicate and repeated_attribution
            with pytest.raises(ValueError, match="variant does not match"):
                await ingest_event(
                    experiments,
                    event_payload.model_copy(
                        update={"event_id": f"bad-{unique}", "variant_id": "wrong"}
                    ),
                )
            analysis = await analyze_experiment(
                experiments, record.experiment_id, artifact_root=tmp_path / "analysis"
            )
            assert analysis.summary["analysis_unit"] == "assigned_user"
            assert analysis.summary["sample_ratio_mismatch"]["status"] == "insufficient_sample_size"

            replay = await create_replay_run(
                experiments,
                dataset_version_id=version,
                experiment_id=record.experiment_id,
                configuration=ReplayConfiguration(
                    minimum_request_interval_seconds=3600, batch_size=10
                ),
                artifact_root=tmp_path / "replay",
            )
            replay = await execute_replay(
                experiments, recommendations, replay, environment="development"
            )
            assert replay.status in {
                ReplayStatus.COMPLETED,
                ReplayStatus.COMPLETED_WITH_ERRORS,
            }
            assert replay.processed_event_count == len(processed.interactions)
            assert replay.request_count > 0
            assert replay.artifact_path and replay.artifact_checksum
            rerun = await execute_replay(
                experiments, recommendations, replay, environment="development"
            )
            assert rerun.processed_event_count == replay.processed_event_count
            processed_before_resume = replay.processed_event_count
            requests_before_resume = replay.request_count
            replay.status = ReplayStatus.RUNNING
            replay.completed_at = None
            replay.checkpoint = {
                **replay.checkpoint,
                "heartbeat_at": (datetime.now(UTC) - timedelta(hours=2)).isoformat(),
                "processed_event_count": replay.processed_event_count,
            }
            await experiments.commit()
            monitoring_repository = MonitoringRepository(session)
            monitoring_window = MonitoringWindow(
                datetime(2000, 1, 1, tzinfo=UTC), datetime.now(UTC)
            )
            replay_window = await monitoring_repository.window_counts(
                monitoring_window.start,
                monitoring_window.end,
                {"replay_run_id": replay.replay_run_id},
            )
            assert replay_window["request_count"] == replay.request_count
            stale_monitor = await run_monitoring(
                monitoring_repository,
                monitoring_type="replay_integrity",
                window=monitoring_window,
                configuration={
                    "minimum_sample_size": 1,
                    "stalled_after_seconds": 60,
                    "source_event_count": (
                        replay.processed_event_count + replay.failed_event_count
                    ),
                },
                artifact_root=tmp_path / "stalled-replay-monitoring",
                subject={"replay_run_id": replay.replay_run_id},
            )
            stale_metrics = {
                metric.metric_name: metric
                for metric in await MonitoringRepository(session).metrics_for_run(
                    stale_monitor.monitoring_run_id
                )
            }
            assert stale_metrics["replay_integrity.stalled_runs"].status == "breach"
            assert (
                stale_metrics["replay_integrity.suitable_for_analysis"].status
                == "invalid_for_analysis"
            )
            replay = await execute_replay(
                experiments, recommendations, replay, environment="development"
            )
            assert replay.status in {
                ReplayStatus.COMPLETED,
                ReplayStatus.COMPLETED_WITH_ERRORS,
            }
            assert replay.processed_event_count == processed_before_resume
            assert replay.request_count == requests_before_resume
            recovered_monitor = await run_monitoring(
                MonitoringRepository(session),
                monitoring_type="replay_integrity",
                window=MonitoringWindow(
                    datetime(2000, 1, 1, tzinfo=UTC),
                    datetime.now(UTC) + timedelta(seconds=1),
                ),
                configuration={
                    "minimum_sample_size": 1,
                    "stalled_after_seconds": 60,
                    "source_event_count": (
                        replay.processed_event_count + replay.failed_event_count
                    ),
                },
                artifact_root=tmp_path / "recovered-replay-monitoring",
                subject={"replay_run_id": replay.replay_run_id},
            )
            recovered_metrics = {
                metric.metric_name: metric
                for metric in await MonitoringRepository(session).metrics_for_run(
                    recovered_monitor.monitoring_run_id
                )
            }
            assert recovered_metrics["replay_integrity.stalled_runs"].status == "healthy"
            assert recovered_metrics["replay_integrity.suitable_for_analysis"].status == "healthy"

        cli_validation = await experiment_cli._run(
            argparse.Namespace(command="validate", experiment_id=record.experiment_id)
        )
        assert cli_validation["valid"] is True
        cli_assignment = await experiment_cli._run(
            argparse.Namespace(
                command="assign", experiment_id=record.experiment_id, user_id=user_id
            )
        )
        assert cli_assignment["assignment_id"] == first_assignment.assignment_id
        cli_inspection = await experiment_cli._run(
            argparse.Namespace(
                command="inspect-user", experiment_id=record.experiment_id, user_id=user_id
            )
        )
        assert cli_inspection["variant_id"] == first_assignment.variant_id
        cli_analysis = await experiment_cli._run(
            argparse.Namespace(
                command="analyze",
                experiment_id=record.experiment_id,
                artifact_root=str(tmp_path / "analysis"),
            )
        )
        assert cli_analysis["analysis_unit"] == "assigned_user"
        replay_status = await replay_cli._run(
            argparse.Namespace(command="status", replay_run_id=replay.replay_run_id)
        )
        assert replay_status["processed_event_count"] == len(processed.interactions)
        replay_resume = await replay_cli._run(
            argparse.Namespace(command="resume", replay_run_id=replay.replay_run_id)
        )
        assert replay_resume["status"] in {
            ReplayStatus.COMPLETED,
            ReplayStatus.COMPLETED_WITH_ERRORS,
        }
        replay_analysis = await replay_cli._run(
            argparse.Namespace(
                command="analyze",
                replay_run_id=replay.replay_run_id,
                artifact_root=str(tmp_path / "analysis"),
            )
        )
        assert replay_analysis["replay_only"] is True

        with TestClient(create_app(service_settings)) as client:
            assert client.get("/experiments").status_code == 200
            assert client.get(f"/experiments/{record.experiment_id}").status_code == 200
            assert client.get(f"/experiments/{record.experiment_id}/variants").status_code == 200
            assert client.get(f"/experiments/{record.experiment_id}/validate").status_code == 200
            assert client.get(f"/experiments/{record.experiment_id}/assignments").status_code == 200
            assert (
                client.get(f"/experiments/{record.experiment_id}/users/{user_id}").status_code
                == 200
            )
            assert (
                client.post(f"/experiments/{record.experiment_id}/assign/{user_id}").status_code
                == 200
            )
            response = client.get(
                f"/recommendations/{user_id}",
                params={"experiment_id": record.experiment_id, "limit": 3},
                headers={"Idempotency-Key": f"api-{unique}"},
            )
            assert response.status_code == 200, response.text
            payload = response.json()
            assert payload["recommendations"]
            assert payload["recommendations"][0]["score_is_probability"] is False
            fallback = client.get(
                f"/recommendations/{user_id}",
                params={"experiment_id": fallback_record.experiment_id, "limit": 3},
                headers={"Idempotency-Key": f"fallback-{unique}"},
            )
            assert fallback.status_code == 200, fallback.text
            fallback_payload = fallback.json()
            assert fallback_payload["experiment_id"] is None
            assert fallback_payload["variant_id"] is None
            assert fallback_payload["assignment_id"] is None
            assert fallback_payload["fallback"] == {
                "used": True,
                "reason": "ineligible: insufficient_history",
                "experimental_assignment_created": False,
            }
            api_event = {
                "event_id": f"api-event-{unique}",
                "user_id": user_id,
                "item_id": payload["recommendations"][0]["item_id"],
                "event_type": "click",
                "timestamp": payload["generated_at"],
                "recommendation_request_id": payload["recommendation_request_id"],
            }
            assert client.post("/events", json=api_event).status_code == 201
            assert client.post("/events", json=api_event).status_code == 200
            assert client.post(f"/experiments/{record.experiment_id}/analyze").status_code == 200
            assert client.get(f"/experiments/{record.experiment_id}/results").status_code == 200
            assert client.get(f"/experiments/{record.experiment_id}/srm").status_code == 200
            assert client.get(f"/experiments/{record.experiment_id}/guardrails").status_code == 200
            assert client.get("/replay-runs").status_code == 200
            assert client.get(f"/replay-runs/{replay.replay_run_id}").status_code == 200
            assert client.get(f"/replay-runs/{replay.replay_run_id}/results").status_code == 200
            assert client.post(f"/replay-runs/{replay.replay_run_id}/resume").status_code == 200
            assert client.post(f"/replay-runs/{replay.replay_run_id}/analyze").status_code == 200

            model_path = Path(model.artifact_path or "") / "model.pkl"
            original = model_path.read_bytes()
            model_path.write_bytes(original + b"corrupt")
            corrupt = client.get(
                f"/recommendations/{user_id}",
                params={"experiment_id": record.experiment_id},
            )
            assert corrupt.status_code == 409
            model_path.write_bytes(original)
    finally:
        await database.dispose()


@pytest.mark.integration
async def test_experiment_migration_downgrade_and_upgrade(service_settings: Settings) -> None:
    del service_settings
    downgrade = subprocess.run(
        ["alembic", "downgrade", "20260722_0008"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert downgrade.returncode == 0, downgrade.stderr
    upgrade = subprocess.run(
        ["alembic", "upgrade", "head"], check=False, capture_output=True, text=True
    )
    assert upgrade.returncode == 0, upgrade.stderr

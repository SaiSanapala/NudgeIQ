"""Docker-backed completion checks for the remaining Milestone 8 blockers."""

import asyncio
import json
import os
import subprocess
import sys
import uuid
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text

import nudgeiq.shadow.service as shadow_service
from nudgeiq.database.session import Database
from nudgeiq.experiments.schemas import ExperimentConfiguration, VariantConfiguration
from nudgeiq.experiments.service import create_experiment, transition_experiment
from nudgeiq.main import create_app
from nudgeiq.models.data import User
from nudgeiq.models.experiments import (
    Experiment,
    ExperimentStatus,
    ExperimentVariant,
    PromotionDecision,
    RecommendationImpression,
    ReplayRun,
)
from nudgeiq.models.operations import (
    FeatureSnapshot,
    RecommendationCandidate,
    RunStatus,
    ShadowDeploymentStatus,
)
from nudgeiq.models.recommendation import ModelVersion, RankingDatasetVersion, TrainingStatus
from nudgeiq.monitoring.advanced import experiment_integrity_metrics
from nudgeiq.monitoring.reference_profiles import (
    approve_reference_profile,
    build_reference_profile,
    current_feature_values,
    load_reference_profile,
    reject_reference_profile,
)
from nudgeiq.monitoring.reports import verify_monitoring_report
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.monitoring.schemas import MonitoringWindow
from nudgeiq.monitoring.service import run_monitoring
from nudgeiq.pipelines.retraining import retraining_evaluation
from nudgeiq.ranking.artifacts import save_ranking_dataset
from nudgeiq.ranking.dataset import build_persisted_ranking_dataset
from nudgeiq.ranking.model import RankerConfiguration
from nudgeiq.ranking.registry import FEATURE_ORDER, FEATURE_SET_VERSION
from nudgeiq.ranking.schemas import (
    RankingDataset,
    RankingDatasetConfiguration,
    RankingRow,
)
from nudgeiq.ranking.service import train_ranker
from nudgeiq.recommendation.artifacts import ArtifactError
from nudgeiq.recommendation.schemas import EligibilityPolicy
from nudgeiq.repositories.data import DataRepository
from nudgeiq.repositories.experiments import ExperimentRepository
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.retrieval.service import create_retrieval_configuration
from nudgeiq.settings import Settings
from nudgeiq.shadow.schemas import ShadowDeploymentConfiguration
from nudgeiq.shadow.service import create_shadow_deployment, transition_shadow_deployment


@pytest.mark.integration
async def test_automatic_reference_and_first_class_monitor_persistence(
    service_settings: Settings, tmp_path: Path
) -> None:
    database = Database(service_settings.database_url)
    try:
        async with database.session_factory() as session:
            operations = MonitoringRepository(session)
            models = RecommendationRepository(session)
            ranking_models = []
            for item in await models.list_models():
                ranking_version = item.configuration.get("ranking_dataset_version_id")
                ranking_dataset = (
                    await models.get_ranking_dataset(str(ranking_version))
                    if ranking_version
                    else None
                )
                if (
                    item.training_status is TrainingStatus.COMPLETED
                    and item.artifact_path
                    and Path(item.artifact_path).is_dir()
                    and ranking_dataset
                    and ranking_dataset.artifact_path
                    and Path(ranking_dataset.artifact_path).is_dir()
                ):
                    ranking_models.append(item)
            if not ranking_models:
                retrievals = await models.list_retrieval_configurations()
                assert retrievals
                retrieval = retrievals[0]
                now = datetime.now(UTC)
                fixture_ranking_dataset = RankingDataset(
                    retrieval.dataset_version_id,
                    retrieval.retrieval_configuration_id,
                    FEATURE_SET_VERSION,
                    FEATURE_ORDER,
                    tuple(
                        RankingRow(
                            query_id=f"q-{split_name}",
                            user_id="reference-user",
                            item_id=f"reference-item-{split_name}",
                            split_name=split_name,  # type: ignore[arg-type]
                            prediction_timestamp=now + timedelta(hours=index),
                            label_window_start=now + timedelta(hours=index),
                            label_window_end=now + timedelta(hours=index + 1),
                            label=index,
                            features={name: float(index) for name in FEATURE_ORDER},
                            retrieval_sources=("popularity",),
                            source_model_versions={"popularity": "fixture"},
                        )
                        for index, split_name in enumerate(("train", "validation"), start=1)
                    ),
                    RankingDatasetConfiguration(candidate_limit=10),
                )
                ranking_id = f"ranking-dataset-reference-{uuid.uuid4().hex[:12]}"
                ranking_path = tmp_path / "ranking-dataset" / ranking_id
                manifest = save_ranking_dataset(
                    fixture_ranking_dataset, ranking_path, {"fixture": True}
                )
                ranking_record = RankingDatasetVersion(
                    ranking_dataset_version_id=ranking_id,
                    dataset_version_id=retrieval.dataset_version_id,
                    retrieval_configuration_id=retrieval.retrieval_configuration_id,
                    feature_set_version=FEATURE_SET_VERSION,
                    artifact_path=str(ranking_path),
                    artifact_checksum=manifest["manifest_checksum"],
                    configuration={"fixture": True},
                    summary={"rows": 2},
                    status=TrainingStatus.COMPLETED,
                )
                await models.create_ranking_dataset(ranking_record)
                model = ModelVersion(
                    model_version_id=f"reference-model-{uuid.uuid4().hex[:12]}",
                    model_name="lambdamart",
                    model_type="learning_to_rank",
                    algorithm="lightgbm_lambdarank",
                    dataset_version_id=retrieval.dataset_version_id,
                    split_configuration={"fit": "ranking_train", "test_access": False},
                    artifact_path=str(ranking_path),
                    artifact_checksum=manifest["manifest_checksum"],
                    configuration={
                        "ranking_dataset_version_id": ranking_id,
                        "feature_set_version": FEATURE_SET_VERSION,
                    },
                    training_started_at=now,
                    training_completed_at=now,
                    training_status=TrainingStatus.COMPLETED,
                    training_event_count=1,
                    training_user_count=1,
                    training_item_count=1,
                    schema_version="ranking-model-v1",
                    code_version="integration-reference",
                )
                await models.create_model(model)
                await models.commit()
                ranking_models.append(model)
            assert ranking_models, "prior ranking integration flow did not persist a ranking model"
            model = ranking_models[0]
            profile = await build_reference_profile(
                operations,
                models,
                model_version_id=model.model_version_id,
                source_split="train",
                artifact_root=tmp_path / "drift-reference",
                extraction_configuration={"histogram_bins": 10, "minimum_sample_size": 1},
            )
            assert load_reference_profile(profile)["source_split"] == "train"
            active = await approve_reference_profile(
                operations, profile.reference_profile_id, approved_by="integration-operator"
            )
            assert active.status == "active"
            dataset = await models.get_ranking_dataset(
                str(model.configuration["ranking_dataset_version_id"])
            )
            assert isinstance(dataset, RankingDatasetVersion)
            run = await run_monitoring(
                operations,
                monitoring_type="feature_drift",
                window=MonitoringWindow(
                    datetime(2000, 1, 1, tzinfo=UTC), datetime(2100, 1, 1, tzinfo=UTC)
                ),
                configuration=json.loads(Path("configs/monitoring-feature-drift.json").read_text()),
                artifact_root=tmp_path / "monitoring",
                subject={"model_version_id": model.model_version_id},
            )
            assert run.reference_window_start is not None
            assert run.status in {
                RunStatus.COMPLETED.value,
                RunStatus.COMPLETED_WITH_WARNINGS.value,
            }
            assert verify_monitoring_report(Path(run.artifact_path or ""))

            experiments = list(
                (await session.scalars(select(Experiment).order_by(Experiment.created_at))).all()
            )
            replays = list((await session.scalars(select(ReplayRun))).all())
            policies = [
                item.targeting_policy_version_id
                for item in (
                    await session.scalars(
                        select(ExperimentVariant).where(
                            ExperimentVariant.targeting_policy_version_id.is_not(None)
                        )
                    )
                ).all()
            ]
            monitor_subjects = {
                "delayed_quality": {},
                "retrieval_sources": {},
                "popularity_bands": {},
                "experiment_integrity": {
                    "experiment_id": experiments[0].experiment_id if experiments else None
                },
                "policy": {"policy_version_id": policies[0] if policies else None},
                "replay_integrity": {
                    "replay_run_id": replays[0].replay_run_id if replays else None
                },
            }
            for monitor_type, subject in monitor_subjects.items():
                monitor = await run_monitoring(
                    operations,
                    monitoring_type=monitor_type,
                    window=MonitoringWindow(
                        datetime(2000, 1, 1, tzinfo=UTC), datetime(2100, 1, 1, tzinfo=UTC)
                    ),
                    configuration=json.loads(
                        Path(
                            f"configs/monitoring-{monitor_type.replace('_', '-')}.json"
                        ).read_text()
                    ),
                    artifact_root=tmp_path / "monitoring",
                    subject=subject,
                )
                assert monitor.status in {
                    RunStatus.COMPLETED.value,
                    RunStatus.COMPLETED_WITH_WARNINGS.value,
                }
                assert verify_monitoring_report(Path(monitor.artifact_path or ""))

        with TestClient(create_app(service_settings)) as client:
            profiles = client.get(
                "/monitoring/reference-profiles",
                params={"model_version_id": model.model_version_id},
            )
            assert profiles.status_code == 200 and profiles.json()
            assert (
                client.get(
                    f"/monitoring/reference-profiles/{profile.reference_profile_id}"
                ).status_code
                == 200
            )
            drift = client.get(
                f"/monitoring/models/{model.model_version_id}/drift", params={"window": "7d"}
            )
            assert drift.status_code == 200
            delayed = client.post(
                "/monitoring/delayed-quality",
                json={"monitoring_type": "delayed_quality", "window": "7d"},
            )
            assert delayed.status_code == 200
    finally:
        await database.dispose()


@pytest.mark.integration
async def test_top_level_retraining_is_validation_only_idempotent_and_manual(
    service_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = Database(service_settings.database_url)
    configuration = json.loads(Path("configs/retraining-evaluation.json").read_text())
    # Keep persisted model identities isolated from artifacts in expired pytest
    # temporary directories left by earlier processes.
    nonce = int(sha256(str(tmp_path).encode()).hexdigest()[:8], 16) / 2**32
    configuration["model_configuration"]["half_life_days"] = 29.0 + nonce
    try:
        async with database.session_factory() as session:
            data = DataRepository(session)
            datasets = await data.list_datasets()
            assert datasets
            run = await retraining_evaluation(
                MonitoringRepository(session),
                RecommendationRepository(session),
                data,
                model_family="retrieval",
                source_dataset_version=datasets[0].dataset_version_id,
                configuration=configuration,
                artifact_root=tmp_path / "pipelines",
                mlflow_tracking_uri=service_settings.mlflow_tracking_uri,
            )
            assert run.status in {
                RunStatus.COMPLETED.value,
                RunStatus.COMPLETED_WITH_WARNINGS.value,
            }
            assert run.result["test_split_used"] is False
            assert run.result["manual_approval_required"] is True
            assert run.result["candidate_model_version_id"]
            decision = await MonitoringRepository(session).get_promotion(
                run.result["promotion_decision_id"]
            )
            assert decision is not None and decision.approved_at is None
            repeated = await retraining_evaluation(
                MonitoringRepository(session),
                RecommendationRepository(session),
                data,
                model_family="retrieval",
                source_dataset_version=datasets[0].dataset_version_id,
                configuration=configuration,
                artifact_root=tmp_path / "pipelines",
                mlflow_tracking_uri=service_settings.mlflow_tracking_uri,
            )
            assert repeated.pipeline_run_id == run.pipeline_run_id
            failed_configuration = json.loads(json.dumps(configuration))
            failed_configuration["model_configuration"]["half_life_days"] += 1.0

            async def fail_training(*args: object, **kwargs: object) -> object:
                raise RuntimeError("controlled candidate training failure")

            monkeypatch.setattr(
                "nudgeiq.pipelines.retraining.train_from_persisted_split",
                fail_training,
            )
            with pytest.raises(RuntimeError, match="controlled candidate training failure"):
                await retraining_evaluation(
                    MonitoringRepository(session),
                    RecommendationRepository(session),
                    data,
                    model_family="retrieval",
                    source_dataset_version=datasets[0].dataset_version_id,
                    configuration=failed_configuration,
                    artifact_root=tmp_path / "failed-pipeline",
                    mlflow_tracking_uri=service_settings.mlflow_tracking_uri,
                )
            failed_runs = [
                item
                for item in await MonitoringRepository(session).list_pipeline_runs()
                if item.error_message
                and "controlled candidate training failure" in item.error_message
            ]
            assert failed_runs
            assert failed_runs[0].status == RunStatus.FAILED.value
            assert failed_runs[0].result["incumbent_unchanged"] is True
            assert failed_runs[0].result["automatic_activation"] is False
    finally:
        await database.dispose()


@pytest.mark.integration
async def test_live_shadow_is_isolated_persisted_and_idempotent(
    service_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = Database(service_settings.database_url)
    try:
        async with database.session_factory() as session:
            models = RecommendationRepository(session)
            valid_retrievals = []
            for retrieval in await models.list_retrieval_configurations():
                records = [
                    await models.get_model(version)
                    for version in retrieval.source_model_versions.values()
                ]
                if (
                    retrieval.status is TrainingStatus.COMPLETED
                    and retrieval.artifact_path
                    and Path(retrieval.artifact_path).is_dir()
                    and all(
                        record is not None
                        and record.artifact_path
                        and Path(record.artifact_path).is_dir()
                        for record in records
                    )
                ):
                    valid_retrievals.append(retrieval)
            assert valid_retrievals
            active = valid_retrievals[0]
            experiments = ExperimentRepository(session)
            experiment = await create_experiment(
                experiments,
                models,
                ExperimentConfiguration(
                    name="automatic-shadow-integration",
                    assignment_salt="automatic-shadow-integration",
                    primary_metric="conversion_rate",
                    variants=[
                        VariantConfiguration(
                            name="control",
                            allocation_basis_points=5_000,
                            is_control=True,
                            retrieval_configuration_id=active.retrieval_configuration_id,
                        ),
                        VariantConfiguration(
                            name="treatment",
                            allocation_basis_points=5_000,
                            retrieval_configuration_id=active.retrieval_configuration_id,
                        ),
                    ],
                ),
            )
            if experiment.status is not ExperimentStatus.ACTIVE:
                experiment = await transition_experiment(
                    experiments, models, experiment.experiment_id, ExperimentStatus.ACTIVE
                )
            budgets = {
                name: int(value) + 1 for name, value in active.configuration["budgets"].items()
            }
            existing = [
                item
                for item in await models.list_retrieval_configurations()
                if item.dataset_version_id == active.dataset_version_id
                and item.source_model_versions == active.source_model_versions
                and item.configuration.get("budgets") == budgets
            ]
            shadow_retrieval = (
                existing[0]
                if existing
                else await create_retrieval_configuration(
                    models,
                    name="automatic-shadow-integration",
                    dataset_version_id=active.dataset_version_id,
                    source_model_versions=active.source_model_versions,
                    budgets=budgets,
                    artifact_root=tmp_path / "retrieval",
                    eligibility=EligibilityPolicy(exclude_purchased=False),
                )
            )
            active_model = next(iter(active.source_model_versions.values()))
            shadow_model = next(iter(shadow_retrieval.source_model_versions.values()))
            operations = MonitoringRepository(session)
            deployment = await create_shadow_deployment(
                operations,
                models,
                ShadowDeploymentConfiguration(
                    active_model_version=active_model,
                    shadow_model_version=shadow_model,
                    active_retrieval_configuration=active.retrieval_configuration_id,
                    shadow_retrieval_configuration=shadow_retrieval.retrieval_configuration_id,
                    traffic_percentage=100,
                    configuration={"integration_artifact_root": str(tmp_path)},
                ),
            )
            if deployment.status == ShadowDeploymentStatus.DRAFT.value:
                deployment = await transition_shadow_deployment(
                    operations, deployment.shadow_deployment_id, ShadowDeploymentStatus.ACTIVE
                )
            user_id = await session.scalar(select(User.user_id).order_by(User.user_id))
            assert user_id

        settings = service_settings.model_copy(
            update={"shadow_artifact_root": str(tmp_path / "shadow"), "shadow_timeout_seconds": 2.0}
        )
        idempotency_key = f"automatic-shadow-{uuid.uuid4()}"
        with TestClient(create_app(settings)) as client:
            response = client.get(
                f"/recommendations/{user_id}",
                params={"experiment_id": experiment.experiment_id, "limit": 5},
                headers={"Idempotency-Key": idempotency_key},
            )
            assert response.status_code == 200, response.text
            visible_items = response.json()["recommendations"]
            repeated = client.get(
                f"/recommendations/{user_id}",
                params={"experiment_id": experiment.experiment_id, "limit": 5},
                headers={"Idempotency-Key": idempotency_key},
            )
            assert repeated.status_code == 200
            assert repeated.json()["recommendations"] == visible_items
            original_generate = shadow_service._generate_shadow

            async def failed_shadow(
                *args: object, **kwargs: object
            ) -> tuple[dict[str, object], float]:
                raise RuntimeError("controlled automatic shadow failure")

            monkeypatch.setattr(shadow_service, "_generate_shadow", failed_shadow)
            failed_key = f"automatic-shadow-failure-{uuid.uuid4()}"
            failed_response = client.get(
                f"/recommendations/{user_id}",
                params={"experiment_id": experiment.experiment_id, "limit": 5},
                headers={"Idempotency-Key": failed_key},
            )
            assert failed_response.status_code == 200
            assert failed_response.json()["recommendations"] == visible_items
            failed_retry = client.get(
                f"/recommendations/{user_id}",
                params={"experiment_id": experiment.experiment_id, "limit": 5},
                headers={"Idempotency-Key": failed_key},
            )
            assert failed_retry.status_code == 200

            async def timed_out_shadow(
                *args: object, **kwargs: object
            ) -> tuple[dict[str, object], float]:
                await asyncio.sleep(0.1)
                return {"items": []}, 100.0

            monkeypatch.setattr(shadow_service, "_generate_shadow", timed_out_shadow)
            timeout_settings = settings.model_copy(update={"shadow_timeout_seconds": 0.01})
            with TestClient(create_app(timeout_settings)) as timeout_client:
                timeout_key = f"automatic-shadow-timeout-{uuid.uuid4()}"
                timeout_response = timeout_client.get(
                    f"/recommendations/{user_id}",
                    params={"experiment_id": experiment.experiment_id, "limit": 5},
                    headers={"Idempotency-Key": timeout_key},
                )
                assert timeout_response.status_code == 200
                assert timeout_response.json()["recommendations"] == visible_items
                assert (
                    timeout_client.get(
                        f"/recommendations/{user_id}",
                        params={"experiment_id": experiment.experiment_id, "limit": 5},
                        headers={"Idempotency-Key": timeout_key},
                    ).status_code
                    == 200
                )
            monkeypatch.setattr(shadow_service, "_generate_shadow", original_generate)
            metrics = client.get(f"/shadow-deployments/{deployment.shadow_deployment_id}/metrics")
            assert metrics.status_code == 200
            assert metrics.json()["sampled_shadow_requests"] == 3
            assert client.get("/shadow-deployments").status_code == 200
            assert (
                client.get(f"/shadow-deployments/{deployment.shadow_deployment_id}").status_code
                == 200
            )
            assert (
                client.post(
                    f"/shadow-deployments/{deployment.shadow_deployment_id}/pause"
                ).status_code
                == 200
            )
            paused_response = client.get(
                f"/recommendations/{user_id}",
                params={"experiment_id": experiment.experiment_id, "limit": 5},
                headers={"Idempotency-Key": f"paused-shadow-{uuid.uuid4()}"},
            )
            assert paused_response.status_code == 200
            assert paused_response.json()["recommendations"] == visible_items
            assert (
                client.post(
                    f"/shadow-deployments/{deployment.shadow_deployment_id}/activate"
                ).status_code
                == 200
            )
            original_active_lookup = MonitoringRepository.active_shadow_deployment

            async def unavailable_shadow_registry(
                self: MonitoringRepository, retrieval_id: str, at: datetime
            ) -> object:
                raise RuntimeError("controlled shadow registry failure")

            monkeypatch.setattr(
                MonitoringRepository,
                "active_shadow_deployment",
                unavailable_shadow_registry,
            )
            unavailable_response = client.get(
                f"/recommendations/{user_id}",
                params={"experiment_id": experiment.experiment_id, "limit": 5},
                headers={"Idempotency-Key": f"unavailable-shadow-{uuid.uuid4()}"},
            )
            assert unavailable_response.status_code == 200
            assert unavailable_response.json()["recommendations"] == visible_items
            monkeypatch.setattr(
                MonitoringRepository,
                "active_shadow_deployment",
                original_active_lookup,
            )

        async with database.session_factory() as session:
            runs = await MonitoringRepository(session).shadows_for_deployment(
                deployment.shadow_deployment_id
            )
            assert len(runs) == 3
            assert {run.status for run in runs} == {"completed", "failed", "timed_out"}
            assert all(run.shown_to_user is False for run in runs)
            assert all(run.artifact_checksum for run in runs)
            failed_run = next(run for run in runs if run.status == "failed")
            timeout_run = next(run for run in runs if run.status == "timed_out")
            assert "controlled automatic shadow failure" in str(failed_run.error_message)
            assert timeout_run.metrics["timeout"] is True
            request_ids = {
                str(run.recommendation_request_id) for run in runs if run.recommendation_request_id
            }
            assert len(
                (
                    await session.scalars(
                        select(RecommendationImpression).where(
                            RecommendationImpression.recommendation_request_id.in_(request_ids)
                        )
                    )
                ).all()
            ) == 3 * len(visible_items)
            assert (
                await session.scalar(
                    select(PromotionDecision).where(
                        PromotionDecision.recommendation_request_id.in_(request_ids)
                    )
                )
                is None
            )
    finally:
        await database.dispose()


@pytest.mark.integration
async def test_live_exact_features_candidates_and_automatic_drift(
    service_settings: Settings, tmp_path: Path
) -> None:
    database = Database(service_settings.database_url)
    try:
        async with database.session_factory() as session:
            models = RecommendationRepository(session)
            retrievals = await models.list_retrieval_configurations()
            assert retrievals
            retrieval = retrievals[0]
            retrieval_id = retrieval.retrieval_configuration_id
            eligibility_data = retrieval.configuration["eligibility"]
            ranking_record = await build_persisted_ranking_dataset(
                models,
                dataset_version_id=retrieval.dataset_version_id,
                retrieval_configuration_id=retrieval_id,
                configuration=RankingDatasetConfiguration(
                    candidate_limit=17,
                    eligibility=EligibilityPolicy(
                        exclude_inactive=bool(eligibility_data["exclude_inactive"]),
                        exclude_purchased=bool(eligibility_data["exclude_purchased"]),
                        exclude_all_interacted=bool(eligibility_data["exclude_all_interacted"]),
                        exclusions=frozenset(eligibility_data["exclusions"]),
                    ),
                ),
                artifact_root=tmp_path / "exact-ranking-datasets",
            )
            ranker = await train_ranker(
                models,
                ranking_dataset_version_id=ranking_record.ranking_dataset_version_id,
                configuration=RankerConfiguration(
                    n_estimators=7,
                    num_leaves=3,
                    min_child_samples=1,
                ),
                artifact_root=tmp_path / "exact-ranking-models",
                code_version="exact-serving-integration",
            )
            experiments = ExperimentRepository(session)
            experiment = await create_experiment(
                experiments,
                models,
                ExperimentConfiguration(
                    name=f"exact-features-{uuid.uuid4()}",
                    assignment_salt="exact-feature-snapshot",
                    primary_metric="conversion_rate",
                    variants=[
                        VariantConfiguration(
                            name="control",
                            allocation_basis_points=5_000,
                            is_control=True,
                            retrieval_configuration_id=retrieval_id,
                            ranking_model_version_id=ranker.model_version_id,
                        ),
                        VariantConfiguration(
                            name="treatment",
                            allocation_basis_points=5_000,
                            retrieval_configuration_id=retrieval_id,
                            ranking_model_version_id=ranker.model_version_id,
                        ),
                    ],
                ),
            )
            await transition_experiment(
                experiments, models, experiment.experiment_id, ExperimentStatus.ACTIVE
            )
            user_id = await session.scalar(select(User.user_id).order_by(User.user_id))
            assert user_id
            reference = await build_reference_profile(
                MonitoringRepository(session),
                models,
                model_version_id=ranker.model_version_id,
                artifact_root=tmp_path / "references",
                extraction_configuration={"minimum_sample_size": 1},
            )
            await approve_reference_profile(
                MonitoringRepository(session),
                reference.reference_profile_id,
                approved_by="integration-operator",
            )
            rejected = await build_reference_profile(
                MonitoringRepository(session),
                models,
                model_version_id=ranker.model_version_id,
                artifact_root=tmp_path / "rejected-references",
                extraction_configuration={"minimum_sample_size": 1, "histogram_bins": 5},
            )
            await reject_reference_profile(
                MonitoringRepository(session),
                rejected.reference_profile_id,
                rejected_by="integration-reviewer",
                reason="controlled incompatible rotation",
            )
            with pytest.raises(ValueError, match="candidate"):
                await approve_reference_profile(
                    MonitoringRepository(session),
                    rejected.reference_profile_id,
                    approved_by="integration-operator",
                )
            corrupt = await build_reference_profile(
                MonitoringRepository(session),
                models,
                model_version_id=ranker.model_version_id,
                artifact_root=tmp_path / "corrupt-references",
                extraction_configuration={"minimum_sample_size": 1, "histogram_bins": 6},
            )
            (Path(corrupt.artifact_path) / "profile.json").write_text("corrupt")
            with pytest.raises(ArtifactError, match="checksum"):
                await approve_reference_profile(
                    MonitoringRepository(session),
                    corrupt.reference_profile_id,
                    approved_by="integration-operator",
                )
            await reject_reference_profile(
                MonitoringRepository(session),
                corrupt.reference_profile_id,
                rejected_by="integration-reviewer",
                reason="checksum verification failed",
            )
            active_reference = await MonitoringRepository(session).active_reference_profile(
                ranker.model_version_id
            )
            assert active_reference
            assert active_reference.reference_profile_id == reference.reference_profile_id

        at = datetime.now(UTC)
        with TestClient(create_app(service_settings)) as client:
            response = client.get(
                f"/recommendations/{user_id}",
                params={"experiment_id": experiment.experiment_id, "limit": 5},
                headers={"Idempotency-Key": f"exact-feature-{uuid.uuid4()}"},
            )
            assert response.status_code == 200, response.text
            request_id = response.json()["recommendation_request_id"]

        async with database.session_factory() as session:
            snapshots = list(
                (
                    await session.scalars(
                        select(FeatureSnapshot)
                        .where(FeatureSnapshot.recommendation_request_id == request_id)
                        .order_by(FeatureSnapshot.entity_id)
                    )
                ).all()
            )
            candidates = list(
                (
                    await session.scalars(
                        select(RecommendationCandidate).where(
                            RecommendationCandidate.recommendation_request_id == request_id
                        )
                    )
                ).all()
            )
            assert snapshots and len(snapshots) == len(candidates)
            expected_order = ranker.configuration["feature_order"]
            assert all(snapshot.feature_order == expected_order for snapshot in snapshots)
            assert all(
                snapshot.feature_set_version == ranker.configuration["feature_set_version"]
                for snapshot in snapshots
            )
            assert all(len(snapshot.snapshot_checksum) == 64 for snapshot in snapshots)
            assert all(
                candidate.popularity_profile_version.startswith("train-popularity:")
                for candidate in candidates
            )
            values, unavailable = await current_feature_values(
                RecommendationRepository(session),
                ranker.model_version_id,
                at - timedelta(minutes=1),
                datetime.now(UTC) + timedelta(minutes=1),
            )
            assert unavailable == {}
            assert list(values) == expected_order
            monitoring = await run_monitoring(
                MonitoringRepository(session),
                monitoring_type="feature_drift",
                window=MonitoringWindow(
                    at - timedelta(minutes=1), datetime.now(UTC) + timedelta(minutes=1)
                ),
                configuration={"minimum_sample_size": 1},
                artifact_root=tmp_path / "monitoring",
                subject={"model_version_id": ranker.model_version_id},
            )
            metrics = await MonitoringRepository(session).metrics_for_run(
                monitoring.monitoring_run_id
            )
            assert metrics
            assert not any(
                metric.metadata_.get("reason")
                == "no approved active reference profile is available"
                for metric in metrics
            )
    finally:
        await database.dispose()


@pytest.mark.integration
async def test_all_critical_experiment_integrity_conditions_persist(
    service_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = Database(service_settings.database_url)
    now = datetime.now(UTC)
    try:
        async with database.session_factory() as session:
            repository = MonitoringRepository(session)
            variants = [
                SimpleNamespace(
                    variant_id="v1",
                    allocation_basis_points=5_000,
                    ranking_model_version_id="rank-v1",
                    uplift_model_version_id="uplift-v1",
                    targeting_policy_version_id="policy-v1",
                    retrieval_configuration_id="retrieval-v1",
                    promotion_enabled=True,
                ),
                SimpleNamespace(
                    variant_id="v2",
                    allocation_basis_points=5_000,
                    ranking_model_version_id=None,
                    uplift_model_version_id=None,
                    targeting_policy_version_id=None,
                    retrieval_configuration_id="retrieval-v2",
                    promotion_enabled=False,
                ),
            ]
            assignments = [
                SimpleNamespace(
                    assignment_id=f"a-{index}",
                    user_id=f"u-{index}",
                    variant_id="v1",
                    assigned_at=now,
                )
                for index in range(99)
            ]
            assignments.append(
                SimpleNamespace(
                    assignment_id="a-duplicate",
                    user_id="u-0",
                    variant_id="v2",
                    assigned_at=now,
                )
            )
            requests = [
                SimpleNamespace(
                    recommendation_request_id="invalid-request",
                    experiment_id="experiment-invalid",
                    assignment_id="a-0",
                    variant_id="v2",
                    ranking_model_version_id="wrong-rank",
                    uplift_model_version_id="wrong-uplift",
                    targeting_policy_version_id="wrong-policy",
                    retrieval_configuration_id="wrong-retrieval",
                    returned_count=1,
                    context={
                        "artifact_version_mismatch": True,
                        "mutual_exclusion_conflict": True,
                        "eligible": False,
                    },
                ),
                SimpleNamespace(
                    recommendation_request_id="missing-assignment",
                    experiment_id="experiment-invalid",
                    assignment_id=None,
                    variant_id="v1",
                    ranking_model_version_id="wrong-rank",
                    uplift_model_version_id="wrong-uplift",
                    targeting_policy_version_id="wrong-policy",
                    retrieval_configuration_id="wrong-retrieval",
                    returned_count=1,
                    context={},
                ),
            ]
            data = {
                "assignments": assignments,
                "requests": requests,
                "variants": variants,
                "impressions": [],
                "promotions": [],
                "experiment": SimpleNamespace(
                    status="completed",
                    end_at=now - timedelta(seconds=1),
                    configuration={"analysis_version": "old"},
                ),
            }

            async def invalid_window(
                start: datetime,
                end: datetime,
                subject: dict[str, str | None] | None = None,
            ) -> dict[str, object]:
                return data

            monkeypatch.setattr(repository, "window_counts", invalid_window)
            run = await run_monitoring(
                repository,
                monitoring_type="experiment_integrity",
                window=MonitoringWindow(now - timedelta(minutes=1), now + timedelta(minutes=1)),
                configuration={
                    "minimum_sample_size": 50,
                    "analysis_version": "current",
                },
                artifact_root=tmp_path / "integrity",
                subject={"experiment_id": "experiment-invalid"},
            )
            metrics = {
                metric.metric_name: metric
                for metric in await repository.metrics_for_run(run.monitoring_run_id)
            }
            required = {
                "duplicate_assignments",
                "assignment_instability",
                "cross_variant_exposure",
                "assignment_after_completion",
                "exposure_while_completed",
                "artifact_version_mismatch",
                "variant_configuration_mismatch",
                "model_version_mismatch",
                "uplift_model_version_mismatch",
                "policy_version_mismatch",
                "mutual_exclusion_conflict",
                "ineligible_user_exposure",
                "missing_assignment_before_exposure",
                "missing_impressions",
                "missing_promotion_decision",
                "analysis_version_mismatch",
            }
            for suffix in required:
                metric = metrics[f"experiment_integrity.{suffix}"]
                assert metric.status == "breach"
                assert metric.severity == "critical"
            assert (
                metrics["experiment_integrity.suitable_for_analysis"].status
                == "invalid_for_analysis"
            )
            assert any(alert.severity == "critical" for alert in await repository.list_alerts())
            paused = experiment_integrity_metrics(
                {
                    **data,
                    "experiment": SimpleNamespace(status="paused", end_at=None, configuration={}),
                },
                {"minimum_sample_size": 50},
            )
            paused_by_name = {metric.name: metric for metric in paused}
            assert paused_by_name["experiment_integrity.exposure_while_paused"].status == "breach"
    finally:
        await database.dispose()


@pytest.mark.integration
async def test_monitoring_and_alert_persistence_failures_are_not_false_healthy(
    service_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = Database(service_settings.database_url)
    now = datetime.now(UTC)
    try:
        async with database.session_factory() as session:
            repository = MonitoringRepository(session)

            async def fail_monitoring_write(*args: object, **kwargs: object) -> None:
                raise RuntimeError("controlled monitoring persistence failure")

            monkeypatch.setattr(repository, "add_run", fail_monitoring_write)
            with pytest.raises(RuntimeError, match="controlled monitoring persistence failure"):
                await run_monitoring(
                    repository,
                    monitoring_type="system",
                    window=MonitoringWindow(now - timedelta(minutes=1), now),
                    configuration={},
                    artifact_root=tmp_path / "monitor-write-failure",
                )
            await repository.rollback()

        async with database.session_factory() as session:
            repository = MonitoringRepository(session)

            async def fail_alert_write(*args: object, **kwargs: object) -> None:
                raise RuntimeError("controlled alert persistence failure")

            monkeypatch.setattr(repository, "add_alert", fail_alert_write)
            with pytest.raises(RuntimeError, match="controlled alert persistence failure"):
                await run_monitoring(
                    repository,
                    monitoring_type="feature_drift",
                    window=MonitoringWindow(now - timedelta(minutes=1), now),
                    configuration={
                        "minimum_sample_size": 1,
                        "reference_features": {"feature": [0.0, 0.0, 0.0]},
                        "current_features": {"feature": [10.0, 10.0, 10.0]},
                        "numeric_drift": {"warning": 0.01, "critical": 0.02},
                    },
                    artifact_root=tmp_path / "alert-write-failure",
                )
            failed = [
                run
                for run in await repository.list_runs()
                if run.monitoring_type == "feature_drift" and run.status == RunStatus.FAILED.value
            ]
            assert failed
            assert "controlled alert persistence failure" in (failed[0].error_message or "")
            assert failed[0].summary == {}

        with TestClient(create_app(service_settings)) as client:
            assert client.get("/health").status_code == 200
    finally:
        await database.dispose()


@pytest.mark.integration
async def test_completion_cli_workflows(service_settings: Settings, tmp_path: Path) -> None:
    database = Database(service_settings.database_url)
    try:
        async with database.session_factory() as session:
            operations = MonitoringRepository(session)
            deployments = await operations.list_shadow_deployments()
            profiles = await operations.list_reference_profiles()
            datasets = await DataRepository(session).list_datasets()
            assert deployments and profiles and datasets
            deployment_id = deployments[0].shadow_deployment_id
            model_id = profiles[0].model_version_id
            dataset_id = datasets[0].dataset_version_id
        environment = os.environ.copy()
        environment.update(
            {
                "NUDGEIQ_POSTGRES_HOST": service_settings.postgres_host,
                "NUDGEIQ_POSTGRES_PORT": str(service_settings.postgres_port),
                "NUDGEIQ_POSTGRES_DB": service_settings.postgres_db,
                "NUDGEIQ_POSTGRES_USER": service_settings.postgres_user,
                "NUDGEIQ_POSTGRES_PASSWORD": service_settings.postgres_password,
                "NUDGEIQ_REDIS_HOST": service_settings.redis_host,
                "NUDGEIQ_REDIS_PORT": str(service_settings.redis_port),
            }
        )
        commands = [
            [sys.executable, "-m", "nudgeiq.shadow.cli", "inspect", deployment_id],
            [
                sys.executable,
                "-m",
                "nudgeiq.monitoring.cli",
                "feature-drift",
                model_id,
                "--window",
                "7d",
            ],
        ]
        config = json.loads(Path("configs/retraining-evaluation.json").read_text())
        cli_nonce = int(sha256(str(tmp_path).encode()).hexdigest()[:8], 16) / 2**32
        config["model_configuration"]["half_life_days"] = 28.0 + cli_nonce
        config_path = tmp_path / "retraining.json"
        config_path.write_text(json.dumps(config))
        commands.append(
            [
                sys.executable,
                "-m",
                "nudgeiq.pipelines.cli",
                "retraining-evaluation",
                "retrieval",
                "--dataset-version",
                dataset_id,
                "--config",
                str(config_path),
                "--artifact-root",
                str(tmp_path / "pipelines"),
            ]
        )
        for command in commands:
            completed = subprocess.run(
                command, check=False, capture_output=True, text=True, env=environment
            )
            assert completed.returncode == 0, completed.stderr
    finally:
        await database.dispose()


@pytest.mark.integration
async def test_completion_migration_round_trip(service_settings: Settings) -> None:
    downgrade = subprocess.run(
        ["alembic", "downgrade", "20260722_0010"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert downgrade.returncode == 0, downgrade.stderr
    database = Database(service_settings.database_url)
    try:
        async with database.engine.connect() as connection:
            assert (
                await connection.scalar(text("SELECT to_regclass('public.shadow_deployments')"))
                is None
            )
            assert (
                await connection.scalar(
                    text("SELECT to_regclass('public.drift_reference_profiles')")
                )
                is None
            )
    finally:
        await database.dispose()
    upgrade = subprocess.run(
        ["alembic", "upgrade", "head"], check=False, capture_output=True, text=True
    )
    assert upgrade.returncode == 0, upgrade.stderr

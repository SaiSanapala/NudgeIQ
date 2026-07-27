"""Seed and verify a deterministic local NudgeIQ demonstration."""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config

from nudgeiq.data.fixtures import synthetic_retailrocket_rows
from nudgeiq.data.pipeline import dataset_version_id, manifest_checksum, process_interaction_rows
from nudgeiq.data.splitting import global_temporal_split
from nudgeiq.database.session import Database
from nudgeiq.experiments.replay import create_replay_run, execute_replay
from nudgeiq.experiments.schemas import (
    ExperimentConfiguration,
    ReplayConfiguration,
    VariantConfiguration,
)
from nudgeiq.experiments.service import (
    create_experiment,
    serve_recommendations,
    transition_experiment,
)
from nudgeiq.models.experiments import ExperimentStatus
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.monitoring.schemas import MonitoringWindow
from nudgeiq.monitoring.service import run_monitoring
from nudgeiq.pipelines.service import record_pipeline_run
from nudgeiq.ranking.dataset import build_persisted_ranking_dataset
from nudgeiq.ranking.model import RankerConfiguration
from nudgeiq.ranking.schemas import RankingDatasetConfiguration
from nudgeiq.ranking.service import train_ranker
from nudgeiq.recommendation.artifacts import load_model
from nudgeiq.recommendation.schemas import EligibilityPolicy
from nudgeiq.recommendation.service import train_from_persisted_split
from nudgeiq.repositories.data import DataRepository
from nudgeiq.repositories.experiments import ExperimentRepository
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.retrieval.service import create_retrieval_configuration, load_generator
from nudgeiq.settings import Settings, get_settings
from nudgeiq.shadow.schemas import ShadowDeploymentConfiguration
from nudgeiq.shadow.service import create_shadow_deployment
from nudgeiq.uplift.model import UpliftModelConfiguration
from nudgeiq.uplift.policy import PolicyConfiguration
from nudgeiq.uplift.schemas import PromotionConfiguration
from nudgeiq.uplift.service import (
    build_targeting_policy,
    build_uplift_dataset,
    train_uplift_model,
)

DEMO_INGEST_CONFIGURATION = {
    "source_format": "retailrocket_events_csv",
    "synthetic_fixture": True,
}
DEMO_DATASET_VERSION = dataset_version_id(
    "retailrocket",
    "synthetic",
    "synthetic-fixture-v1",
    DEMO_INGEST_CONFIGURATION,
)


async def _train_or_resolve_model(
    repository: RecommendationRepository,
    *,
    kind: str,
    configuration: dict[str, Any],
    artifact_root: Path,
) -> Any:
    """Make demo seeding rerunnable while preserving registry and checksum guarantees."""
    try:
        return await train_from_persisted_split(
            repository,
            kind=kind,  # type: ignore[arg-type]
            dataset_version_id=DEMO_DATASET_VERSION,
            configuration=configuration,
            artifact_root=artifact_root,
            code_version="demo-v1",
        )
    except FileExistsError as error:
        identifier = str(error).rsplit(": ", 1)[-1]
        record = await repository.get_model(identifier)
        if (
            record is None
            or record.training_status.value != "completed"
            or not record.artifact_path
            or not record.artifact_checksum
        ):
            raise RuntimeError(f"existing demo model is not reusable: {identifier}") from error
        _, manifest = load_model(record.artifact_path)
        if manifest["manifest_checksum"] != record.artifact_checksum:
            raise RuntimeError(f"existing demo model checksum mismatch: {identifier}") from error
        return record


async def _create_or_resolve_retrieval(
    repository: RecommendationRepository,
    **configuration: Any,
) -> Any:
    try:
        return await create_retrieval_configuration(repository, **configuration)
    except FileExistsError as error:
        identifier = str(error).rsplit(": ", 1)[-1]
        record = await repository.get_retrieval_configuration(identifier)
        if record is None or record.status.value != "completed":
            raise RuntimeError(
                f"existing demo retrieval configuration is not reusable: {identifier}"
            ) from error
        await load_generator(repository, identifier)
        return record


async def setup_demo(settings: Settings) -> dict[str, Any]:
    """Create a real, compact workflow using deterministic synthetic source records."""
    database = Database(settings.database_url)
    artifacts = Path("artifacts/demo")
    processed = process_interaction_rows(synthetic_retailrocket_rows())
    try:
        async with database.session_factory.begin() as session:
            data = DataRepository(session)
            if await data.get_dataset(DEMO_DATASET_VERSION) is None:
                await data.persist_processed_dataset(
                    processed,
                    DEMO_DATASET_VERSION,
                    "retailrocket",
                    "synthetic",
                    "synthetic-fixture-v1",
                    manifest_checksum(processed, DEMO_INGEST_CONFIGURATION),
                    DEMO_INGEST_CONFIGURATION,
                    "demo-ingestion-v1",
                    datetime.now(UTC),
                    0,
                )
                await data.persist_splits(
                    DEMO_DATASET_VERSION,
                    global_temporal_split(processed.interactions),
                )
        async with database.session_factory() as session:
            recommendations = RecommendationRepository(session)
            popularity = await _train_or_resolve_model(
                recommendations,
                kind="popularity",
                configuration={},
                artifact_root=artifacts / "models",
            )
            als = await _train_or_resolve_model(
                recommendations,
                kind="matrix_factorization",
                configuration={"factors": 8, "iterations": 4, "random_state": 20260727},
                artifact_root=artifacts / "models",
            )
            retrieval = await _create_or_resolve_retrieval(
                recommendations,
                name="demo-selected-retrieval",
                dataset_version_id=DEMO_DATASET_VERSION,
                source_model_versions={
                    "popularity": popularity.model_version_id,
                    "als": als.model_version_id,
                },
                budgets={"popularity": 20, "als": 20},
                artifact_root=artifacts / "retrieval",
                eligibility=EligibilityPolicy(exclude_purchased=False),
            )
            shadow_retrieval = await _create_or_resolve_retrieval(
                recommendations,
                name="demo-shadow-popularity",
                dataset_version_id=DEMO_DATASET_VERSION,
                source_model_versions={"popularity": popularity.model_version_id},
                budgets={"popularity": 20},
                artifact_root=artifacts / "retrieval",
                eligibility=EligibilityPolicy(exclude_purchased=False),
            )
            ranking_dataset = await build_persisted_ranking_dataset(
                recommendations,
                dataset_version_id=DEMO_DATASET_VERSION,
                retrieval_configuration_id=retrieval.retrieval_configuration_id,
                configuration=RankingDatasetConfiguration(
                    candidate_limit=20,
                    eligibility=EligibilityPolicy(exclude_purchased=False),
                ),
                artifact_root=artifacts / "ranking-datasets",
            )
            ranker = await train_ranker(
                recommendations,
                ranking_dataset_version_id=ranking_dataset.ranking_dataset_version_id,
                configuration=RankerConfiguration(
                    n_estimators=12,
                    num_leaves=7,
                    min_child_samples=1,
                    random_seed=20260727,
                ),
                artifact_root=artifacts / "ranking-models",
                code_version="demo-v1",
            )
            uplift_dataset = await build_uplift_dataset(
                recommendations,
                dataset_version_id=DEMO_DATASET_VERSION,
                promotion=PromotionConfiguration(
                    promotion_id="demo-ten-percent",
                    discount_percentage=0.10,
                    random_seed=20260727,
                ),
                artifact_root=artifacts / "uplift-datasets",
            )
            uplift = await train_uplift_model(
                recommendations,
                uplift_dataset_version_id=uplift_dataset.uplift_dataset_version_id,
                approach="two_model",
                configuration=UpliftModelConfiguration(
                    n_estimators=20, max_depth=2, random_seed=20260727
                ),
                artifact_root=artifacts / "uplift-models",
            )
            policy = await build_targeting_policy(
                recommendations,
                model_version_id=uplift.model_version_id,
                configuration=PolicyConfiguration(
                    "profit", maximum_target_fraction=0.5, maximum_budget=100.0
                ),
                artifact_root=artifacts / "policies",
            )
            experiments = ExperimentRepository(session)
            experiment = await create_experiment(
                experiments,
                recommendations,
                ExperimentConfiguration(
                    experiment_id="demo-personalization-v1",
                    name="Demo personalization and promotion policy",
                    description="Synthetic-fixture demonstration; not a production experiment.",
                    hypothesis="A ranked treatment illustrates end-to-end provenance.",
                    assignment_salt="nudgeiq-demo-v1",
                    primary_metric="conversion_rate",
                    source="demo",
                    metadata={"evidence_type": "synthetic_fixture", "demo": True},
                    variants=[
                        VariantConfiguration(
                            name="control",
                            allocation_basis_points=5000,
                            is_control=True,
                            retrieval_configuration_id=retrieval.retrieval_configuration_id,
                        ),
                        VariantConfiguration(
                            name="ranked-promotion",
                            allocation_basis_points=5000,
                            retrieval_configuration_id=retrieval.retrieval_configuration_id,
                            ranking_model_version_id=ranker.model_version_id,
                            uplift_model_version_id=uplift.model_version_id,
                            targeting_policy_version_id=policy.targeting_policy_version_id,
                            promotion_enabled=True,
                        ),
                    ],
                ),
            )
            if experiment.status is ExperimentStatus.DRAFT:
                experiment = await transition_experiment(
                    experiments,
                    recommendations,
                    experiment.experiment_id,
                    ExperimentStatus.ACTIVE,
                )
            served = await serve_recommendations(
                experiments,
                recommendations,
                experiment_id_value=experiment.experiment_id,
                user_id="1",
                limit=5,
                environment=settings.environment,
                idempotency_key="demo-initial-request-v1",
            )
            replay = await create_replay_run(
                experiments,
                dataset_version_id=DEMO_DATASET_VERSION,
                experiment_id=experiment.experiment_id,
                configuration=ReplayConfiguration(
                    minimum_request_interval_seconds=3600,
                    batch_size=100,
                    seed=20260727,
                ),
                artifact_root=artifacts / "replay",
            )
            replay = await execute_replay(
                experiments,
                recommendations,
                replay,
                environment=settings.environment,
            )
            operations = MonitoringRepository(session)
            shadow = await create_shadow_deployment(
                operations,
                recommendations,
                ShadowDeploymentConfiguration(
                    active_model_version=als.model_version_id,
                    shadow_model_version=popularity.model_version_id,
                    active_retrieval_configuration=retrieval.retrieval_configuration_id,
                    shadow_retrieval_configuration=shadow_retrieval.retrieval_configuration_id,
                    traffic_percentage=100.0,
                    eligibility={"include_user_ids": ["1", "2", "3"]},
                    configuration={
                        "evidence_type": "local_demo",
                        "activation_required": True,
                    },
                ),
            )
            pipeline = await record_pipeline_run(
                operations,
                name="demo-verification",
                trigger="demo_setup",
                configuration={"dataset_version_id": DEMO_DATASET_VERSION, "demo": True},
            )
            monitoring = await run_monitoring(
                operations,
                monitoring_type="system",
                window=MonitoringWindow(
                    datetime(2024, 1, 1, tzinfo=UTC),
                    datetime.now(UTC),
                ),
                configuration={
                    "minimum_sample_size": 1,
                    "evidence_type": "local_demo",
                    "rules": [
                        {
                            "metric": "request_count",
                            "threshold": 0.0,
                            "comparison": "max",
                            "severity": "warning",
                            "minimum_sample_size": 1,
                            "response_recommendation": (
                                "Review this deliberately strict local-demo request-volume warning."
                            ),
                        }
                    ],
                },
                artifact_root=artifacts / "monitoring",
            )
            return {
                "status": "ready",
                "evidence_type": "synthetic_fixture",
                "dataset_version_id": DEMO_DATASET_VERSION,
                "retrieval_configuration_id": retrieval.retrieval_configuration_id,
                "ranking_model_version_id": ranker.model_version_id,
                "uplift_model_version_id": uplift.model_version_id,
                "targeting_policy_version_id": policy.targeting_policy_version_id,
                "experiment_id": experiment.experiment_id,
                "recommendation_request_id": served.request_id,
                "recommendation_count": len(served.recommendations),
                "replay_run_id": replay.replay_run_id,
                "pipeline_run_id": pipeline.pipeline_run_id,
                "monitoring_run_id": monitoring.monitoring_run_id,
                "shadow_deployment_id": shadow.shadow_deployment_id,
                "claims": [
                    "synthetic fixture",
                    "local functional demonstration",
                    "not production certified",
                    "no real causal-impact claim",
                ],
            }
    finally:
        await database.dispose()


async def verify_demo(settings: Settings) -> dict[str, Any]:
    database = Database(settings.database_url)
    try:
        async with database.session_factory() as session:
            data = DataRepository(session)
            dataset = await data.get_dataset(DEMO_DATASET_VERSION)
            experiments = ExperimentRepository(session)
            experiment = await experiments.get_experiment("demo-personalization-v1")
            if dataset is None or experiment is None:
                raise RuntimeError("demo is not seeded; run demo setup first")
            models = await RecommendationRepository(session).list_models()
            if not any(
                model.dataset_version_id == DEMO_DATASET_VERSION
                and model.training_status.value == "completed"
                for model in models
            ):
                raise RuntimeError("demo has no completed model")
            return {
                "status": "ready",
                "dataset_version_id": dataset.dataset_version_id,
                "experiment_id": experiment.experiment_id,
                "experiment_status": experiment.status,
                "model_count": sum(
                    model.dataset_version_id == DEMO_DATASET_VERSION
                    and model.code_version == "demo-v1"
                    for model in models
                ),
                "evidence_type": "synthetic_fixture",
            }
    finally:
        await database.dispose()


def reset_demo(settings: Settings, confirmed: bool) -> dict[str, str]:
    """Reset only a dedicated demo database; refuse broad destructive cleanup."""
    if not settings.demo_mode or not settings.postgres_db.endswith("_demo"):
        raise RuntimeError(
            "demo reset is restricted to NUDGEIQ_DEMO_MODE=true and a database ending in _demo"
        )
    if not confirmed:
        raise RuntimeError("demo reset requires --confirm")
    artifact_parent = (Path.cwd() / "artifacts").resolve()
    artifact_root = Path("artifacts/demo")
    resolved_artifact_root = artifact_root.resolve()
    if resolved_artifact_root.parent != artifact_parent or artifact_root.is_symlink():
        raise RuntimeError("demo artifact path failed safe-root validation")
    configuration = Config("alembic.ini")
    command.downgrade(configuration, "base")
    command.upgrade(configuration, "head")
    if artifact_root.exists():
        shutil.rmtree(artifact_root)
    return {
        "status": "reset",
        "database": settings.postgres_db,
        "artifacts": "removed",
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m nudgeiq.demo.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup")
    commands.add_parser("verify")
    reset = commands.add_parser("reset")
    reset.add_argument("--confirm", action="store_true")
    arguments = parser.parse_args()
    settings = get_settings()
    try:
        if arguments.command == "setup":
            result = asyncio.run(setup_demo(settings))
        elif arguments.command == "verify":
            result = asyncio.run(verify_demo(settings))
        else:
            result = reset_demo(settings, bool(arguments.confirm))
        print(json.dumps(result, default=str, sort_keys=True, indent=2))
    except Exception as error:
        print(f"demo command failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()

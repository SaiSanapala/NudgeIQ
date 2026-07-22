"""PostgreSQL-backed Milestone 3 production-flow verification."""

import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

from nudgeiq.data.fixtures import synthetic_retailrocket_rows
from nudgeiq.data.pipeline import dataset_version_id, manifest_checksum, process_interaction_rows
from nudgeiq.data.splitting import global_temporal_split
from nudgeiq.database.session import Database
from nudgeiq.models.data import SplitName
from nudgeiq.models.recommendation import TrainingStatus
from nudgeiq.recommendation.artifacts import load_model
from nudgeiq.recommendation.schemas import EligibilityPolicy
from nudgeiq.recommendation.service import evaluate_persisted_model, train_from_persisted_split
from nudgeiq.repositories.data import DataRepository
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.settings import Settings


@pytest.mark.integration
async def test_persisted_training_artifacts_registry_and_evaluation(
    service_settings: Settings, tmp_path: Path
) -> None:
    migration = subprocess.run(
        ["alembic", "upgrade", "head"], check=False, capture_output=True, text=True
    )
    assert migration.returncode == 0, migration.stderr
    processed = process_interaction_rows(synthetic_retailrocket_rows())
    configuration = {"source_format": "retailrocket_events_csv", "synthetic_fixture": True}
    version = dataset_version_id("retailrocket", "synthetic", "synthetic-fixture-v1", configuration)
    database = Database(service_settings.database_url)
    try:
        async with database.session_factory.begin() as session:
            data_repository = DataRepository(session)
            await data_repository.persist_processed_dataset(
                processed,
                version,
                "retailrocket",
                "synthetic",
                "synthetic-fixture-v1",
                manifest_checksum(processed, configuration),
                configuration,
                str(uuid.uuid4()),
                processed.interactions[0].ingested_at,
                0,
            )
            await data_repository.persist_splits(
                version, global_temporal_split(processed.interactions)
            )

        trained_versions: dict[str, str] = {}
        for kind in ("popularity", "category_popularity", "item_cf", "matrix_factorization"):
            async with database.session_factory() as session:
                repository = RecommendationRepository(session)
                loaded = await repository.load_training_data(version)
                assert loaded.split_name is SplitName.TRAIN
                assert all(event.split_name is SplitName.TRAIN for event in loaded.events)
                record = await train_from_persisted_split(
                    repository,
                    kind=kind,
                    dataset_version_id=version,
                    configuration={"factors": 4, "iterations": 2}
                    if kind == "matrix_factorization"
                    else {},
                    artifact_root=tmp_path,
                    code_version=f"integration-{kind}-{uuid.uuid4()}",
                )
                trained_versions[kind] = record.model_version_id
                assert record.training_status is TrainingStatus.COMPLETED
                assert record.artifact_path is not None
                model: Any
                model, manifest = load_model(record.artifact_path)
                assert manifest["dataset_version_id"] == version
                assert model.model_version == record.model_version_id

        async with database.session_factory() as session:
            repository = RecommendationRepository(session)
            popularity = await repository.get_model(trained_versions["popularity"])
            assert popularity is not None
            results = await evaluate_persisted_model(
                repository,
                model_version_id=popularity.model_version_id,
                evaluated_split=SplitName.VALIDATION,
                policy=EligibilityPolicy(),
            )
            await session.commit()
            assert {result.metric_k for result in results if result.metric_k} == {5, 10, 20}
            assert {result.user_segment for result in results} >= {"all"}

        cli_code_version = f"cli-integration-{uuid.uuid4()}"
        cli_environment = os.environ.copy()
        cli_environment.update(
            {
                "NUDGEIQ_POSTGRES_HOST": service_settings.postgres_host,
                "NUDGEIQ_POSTGRES_PORT": str(service_settings.postgres_port),
                "NUDGEIQ_POSTGRES_DB": service_settings.postgres_db,
                "NUDGEIQ_POSTGRES_USER": service_settings.postgres_user,
                "NUDGEIQ_POSTGRES_PASSWORD": service_settings.postgres_password,
                "NUDGEIQ_CODE_VERSION": cli_code_version,
            }
        )
        cli_train = subprocess.run(
            [
                sys.executable,
                "-m",
                "nudgeiq.recommendation.cli",
                "train-popularity",
                version,
                "--artifact-root",
                str(tmp_path / "cli-models"),
            ],
            check=False,
            capture_output=True,
            text=True,
            env=cli_environment,
        )
        assert cli_train.returncode == 0, cli_train.stderr
        async with database.session_factory() as session:
            cli_model = next(
                record
                for record in await RecommendationRepository(session).list_models()
                if record.code_version == cli_code_version
            )
        cli_evaluate = subprocess.run(
            [
                sys.executable,
                "-m",
                "nudgeiq.recommendation.cli",
                "evaluate",
                cli_model.model_version_id,
                "--split",
                "validation",
                "--include-prior-purchases",
                "--output-dir",
                str(tmp_path / "cli-evaluations"),
            ],
            check=False,
            capture_output=True,
            text=True,
            env=cli_environment,
        )
        assert cli_evaluate.returncode == 0, cli_evaluate.stderr

        async with database.session_factory() as session:
            with pytest.raises(ValueError, match="no persisted train"):
                await RecommendationRepository(session).load_training_data("different-version")
    finally:
        await database.dispose()

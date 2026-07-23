"""Docker-backed Milestone 5 production-flow verification."""

import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nudgeiq.data.fixtures import synthetic_retailrocket_rows
from nudgeiq.data.pipeline import dataset_version_id, manifest_checksum, process_interaction_rows
from nudgeiq.data.splitting import global_temporal_split
from nudgeiq.database.session import Database
from nudgeiq.main import create_app
from nudgeiq.models.recommendation import TrainingStatus
from nudgeiq.ranking.artifacts import load_ranking_dataset
from nudgeiq.ranking.dataset import build_persisted_ranking_dataset
from nudgeiq.ranking.model import LambdaMARTRanker, RankerConfiguration
from nudgeiq.ranking.schemas import RankingDatasetConfiguration
from nudgeiq.ranking.service import (
    evaluate_ranker,
    ranker_version_id,
    train_ranker,
    tune_ranker,
)
from nudgeiq.recommendation.artifacts import load_model
from nudgeiq.recommendation.schemas import EligibilityPolicy
from nudgeiq.recommendation.service import train_from_persisted_split
from nudgeiq.repositories.data import DataRepository
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.retrieval.service import create_retrieval_configuration
from nudgeiq.settings import Settings


@pytest.mark.integration
async def test_ranking_production_flow(service_settings: Settings, tmp_path: Path) -> None:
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
                str(uuid.uuid4()),
                processed.interactions[0].ingested_at,
                0,
            )
            await data_repository.persist_splits(
                version, global_temporal_split(processed.interactions)
            )
        source_versions: dict[str, str] = {}
        for source, kind, configuration in (
            ("popularity", "popularity", {}),
            ("als", "matrix_factorization", {"factors": 4, "iterations": 2}),
        ):
            async with database.session_factory() as session:
                record = await train_from_persisted_split(
                    RecommendationRepository(session),
                    kind=kind,  # type: ignore[arg-type]
                    dataset_version_id=version,
                    configuration=configuration,
                    artifact_root=tmp_path / "sources",
                    code_version=f"ranking-integration-{source}-{uuid.uuid4()}",
                )
                source_versions[source] = record.model_version_id
        async with database.session_factory() as session:
            repository = RecommendationRepository(session)
            retrieval = await create_retrieval_configuration(
                repository,
                name="ranking-integration-selected",
                dataset_version_id=version,
                source_model_versions=source_versions,
                budgets={"popularity": 20, "als": 20},
                artifact_root=tmp_path / "retrieval",
                eligibility=EligibilityPolicy(),
            )
            ranking_record = await build_persisted_ranking_dataset(
                repository,
                dataset_version_id=version,
                retrieval_configuration_id=retrieval.retrieval_configuration_id,
                configuration=RankingDatasetConfiguration(candidate_limit=20),
                artifact_root=tmp_path / "ranking-datasets",
            )
            assert ranking_record.status is TrainingStatus.COMPLETED
            assert ranking_record.artifact_path
            ranking_dataset, ranking_manifest = load_ranking_dataset(
                Path(ranking_record.artifact_path)
            )
            assert ranking_manifest["manifest_checksum"] == ranking_record.artifact_checksum
            assert {row.split_name for row in ranking_dataset.rows} == {"train", "validation"}
            assert all(
                row.prediction_timestamp < row.label_window_end for row in ranking_dataset.rows
            )
            rerun = await build_persisted_ranking_dataset(
                repository,
                dataset_version_id=version,
                retrieval_configuration_id=retrieval.retrieval_configuration_id,
                configuration=RankingDatasetConfiguration(candidate_limit=20),
                artifact_root=tmp_path / "ranking-datasets",
            )
            assert rerun.ranking_dataset_version_id == ranking_record.ranking_dataset_version_id
            model_record = await train_ranker(
                repository,
                ranking_dataset_version_id=ranking_record.ranking_dataset_version_id,
                configuration=RankerConfiguration(
                    n_estimators=8, num_leaves=3, min_child_samples=1
                ),
                artifact_root=tmp_path / "ranking-models",
                code_version="ranking-integration",
            )
            assert model_record.training_status is TrainingStatus.COMPLETED
            assert model_record.artifact_path
            model, model_manifest = load_model(model_record.artifact_path, LambdaMARTRanker)
            assert model_manifest["manifest_checksum"] == model_record.artifact_checksum
            validation_rows = ranking_dataset.rows_for("validation")
            before = model.predict(validation_rows)
            restored, _ = load_model(model_record.artifact_path, LambdaMARTRanker)
            assert (before == restored.predict(validation_rows)).all()
            report = await evaluate_ranker(
                repository,
                model_version_id=model_record.model_version_id,
                evaluated_split="validation",
                output_root=tmp_path / "evaluations",
            )
            assert set(report["comparisons"]) >= {"lambdamart", "reciprocal_rank", "als_only"}
            assert report["score_semantics"].endswith("not a probability")
            tuning = await tune_ranker(
                repository,
                ranking_dataset_version_id=ranking_record.ranking_dataset_version_id,
                configurations=[
                    RankerConfiguration(n_estimators=5, num_leaves=3, min_child_samples=1),
                    RankerConfiguration(n_estimators=8, num_leaves=3, min_child_samples=1),
                ],
                artifact_root=tmp_path / "ranking-tuning",
                model_artifact_root=tmp_path / "tuned-models",
            )
            assert tuning["test_access"] is False
            assert tuning["selected_model_version_id"]
            evaluation_rows = [
                result
                for result in await repository.list_evaluations()
                if result.model_version_id == model_record.model_version_id
            ]
            assert evaluation_rows
            assert {result.metric_k for result in evaluation_rows} >= {5, 10, 20}
            failed_configuration = RankerConfiguration(
                n_estimators=6, num_leaves=3, min_child_samples=1
            )
            blocked_root = tmp_path / "blocked-artifact-root"
            blocked_root.write_text("not a directory")
            with pytest.raises(OSError):
                await train_ranker(
                    repository,
                    ranking_dataset_version_id=ranking_record.ranking_dataset_version_id,
                    configuration=failed_configuration,
                    artifact_root=blocked_root,
                    code_version="ranking-failed-write",
                )
            failed_version = ranker_version_id(
                ranking_record.ranking_dataset_version_id,
                retrieval.retrieval_configuration_id,
                ranking_dataset.feature_set_version,
                failed_configuration,
                "ranking-failed-write",
            )
            failed_record = await repository.get_model(failed_version)
            assert failed_record is not None
            assert failed_record.training_status is TrainingStatus.FAILED

        environment = os.environ.copy()
        environment.update(
            {
                "NUDGEIQ_POSTGRES_HOST": service_settings.postgres_host,
                "NUDGEIQ_POSTGRES_PORT": str(service_settings.postgres_port),
                "NUDGEIQ_POSTGRES_DB": service_settings.postgres_db,
                "NUDGEIQ_POSTGRES_USER": service_settings.postgres_user,
                "NUDGEIQ_POSTGRES_PASSWORD": service_settings.postgres_password,
            }
        )
        cli = subprocess.run(
            [
                sys.executable,
                "-m",
                "nudgeiq.ranking.cli",
                "validate-dataset",
                ranking_record.ranking_dataset_version_id,
            ],
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
        assert cli.returncode == 0, cli.stderr

        def run_cli(arguments: list[str]) -> dict[str, object]:
            completed = subprocess.run(
                [sys.executable, "-m", "nudgeiq.ranking.cli", *arguments],
                env=environment,
                check=False,
                capture_output=True,
                text=True,
            )
            assert completed.returncode == 0, completed.stderr
            import json

            payload = json.loads(completed.stdout)
            assert isinstance(payload, dict)
            return payload

        build_result = run_cli(
            [
                "build-dataset",
                version,
                retrieval.retrieval_configuration_id,
                "--candidate-limit",
                "20",
                "--artifact-root",
                str(tmp_path / "ranking-datasets"),
            ]
        )
        assert (
            build_result["ranking_dataset_version_id"] == ranking_record.ranking_dataset_version_id
        )
        train_result = run_cli(
            [
                "train",
                ranking_record.ranking_dataset_version_id,
                "--configuration",
                '{"n_estimators":8,"num_leaves":3,"min_child_samples":1}',
                "--artifact-root",
                str(tmp_path / "ranking-models"),
            ]
        )
        cli_model_version = str(train_result["model_version_id"])
        run_cli(
            [
                "evaluate",
                cli_model_version,
                "--split",
                "validation",
                "--output-root",
                str(tmp_path / "cli-evaluations"),
            ]
        )
        run_cli(
            [
                "compare",
                cli_model_version,
                "--output-root",
                str(tmp_path / "cli-evaluations"),
            ]
        )
        cli_user = ranking_dataset.rows_for("validation")[0].user_id
        inspection = run_cli(["inspect-user", cli_model_version, cli_user, "--limit", "5"])
        assert inspection["score_semantics"] == "relative ranking score; not a probability"
        run_cli(["feature-report", ranking_record.ranking_dataset_version_id])
        tuning_config = tmp_path / "ranker-tuning.json"
        tuning_config.write_text('[{"n_estimators":5,"num_leaves":3,"min_child_samples":1}]\n')
        run_cli(
            [
                "tune",
                ranking_record.ranking_dataset_version_id,
                "--config",
                str(tuning_config),
                "--artifact-root",
                str(tmp_path / "ranking-tuning-cli"),
                "--model-artifact-root",
                str(tmp_path / "ranking-models-cli"),
            ]
        )

        with TestClient(create_app(service_settings)) as client:
            assert client.get("/ranking-datasets/missing").status_code == 404
            assert client.get("/ranking-models/missing").status_code == 404
            assert client.get("/ranking-datasets").status_code == 200
            assert (
                client.get(
                    f"/ranking-datasets/{ranking_record.ranking_dataset_version_id}"
                ).status_code
                == 200
            )
            assert client.get("/ranking-models").status_code == 200
            assert client.get(f"/ranking-models/{model_record.model_version_id}").status_code == 200
            assert (
                client.get(f"/ranking-models/{model_record.model_version_id}/features").status_code
                == 200
            )
            assert (
                client.get(f"/ranking-models/{model_record.model_version_id}/metrics").status_code
                == 200
            )
            assert (
                client.get(f"/ranking-comparisons/{model_record.model_version_id}").status_code
                == 200
            )
            user_id = ranking_dataset.rows_for("validation")[0].user_id
            response = client.get(
                f"/ranking-models/{model_record.model_version_id}/recommendations/{user_id}"
            )
            assert response.status_code == 200
            assert response.json()["score_semantics"].endswith("not a probability")
            assert (
                client.get(
                    f"/ranking-models/{model_record.model_version_id}/recommendations/missing-user"
                ).status_code
                == 404
            )
            model_file = Path(model_record.artifact_path) / "model.pkl"
            original_model = model_file.read_bytes()
            model_file.write_bytes(b"corrupt")
            assert (
                client.get(f"/ranking-models/{model_record.model_version_id}/features").status_code
                == 409
            )
            model_file.write_bytes(original_model)
            dataset_file = Path(ranking_record.artifact_path) / "summary.json"
            original_summary = dataset_file.read_bytes()
            dataset_file.write_bytes(b"corrupt")
            assert (
                client.get(
                    f"/ranking-datasets/{ranking_record.ranking_dataset_version_id}"
                ).status_code
                == 409
            )
            dataset_file.write_bytes(original_summary)
    finally:
        await database.dispose()


@pytest.mark.integration
async def test_ranking_migration_downgrade_and_upgrade(service_settings: Settings) -> None:
    downgrade = subprocess.run(
        ["alembic", "downgrade", "20260721_0006"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert downgrade.returncode == 0, downgrade.stderr
    upgrade = subprocess.run(
        ["alembic", "upgrade", "head"], check=False, capture_output=True, text=True
    )
    assert upgrade.returncode == 0, upgrade.stderr

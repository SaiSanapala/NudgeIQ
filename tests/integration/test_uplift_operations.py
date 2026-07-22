"""Docker-backed Milestone 6 production-flow verification on the synthetic fixture."""

import subprocess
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
from nudgeiq.repositories.data import DataRepository
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.settings import Settings
from nudgeiq.uplift.artifacts import load_uplift_dataset
from nudgeiq.uplift.model import UpliftModelConfiguration
from nudgeiq.uplift.policy import PolicyConfiguration
from nudgeiq.uplift.schemas import HIDDEN_COLUMNS, PromotionConfiguration
from nudgeiq.uplift.service import (
    build_targeting_policy,
    build_uplift_dataset,
    compare_policies,
    evaluate_uplift_model,
    train_uplift_model,
    tune_uplift_models,
)


@pytest.mark.integration
async def test_uplift_production_flow(service_settings: Settings, tmp_path: Path) -> None:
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
    promotion = PromotionConfiguration(promotion_id=f"integration-{uuid.uuid4()}", random_seed=73)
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
        async with database.session_factory() as session:
            repository = RecommendationRepository(session)
            dataset_record = await build_uplift_dataset(
                repository,
                dataset_version_id=version,
                promotion=promotion,
                artifact_root=tmp_path / "datasets",
            )
            assert dataset_record.status is TrainingStatus.COMPLETED
            assert dataset_record.artifact_path
            dataset, manifest = load_uplift_dataset(Path(dataset_record.artifact_path))
            assert manifest["manifest_checksum"] == dataset_record.artifact_checksum
            assert {row.split_name for row in dataset.rows} == {"train", "validation"}
            assert HIDDEN_COLUMNS.isdisjoint(dataset.feature_order)
            assert dataset_record.summary["test_contexts_accessed"] == 0
            rerun = await build_uplift_dataset(
                repository,
                dataset_version_id=version,
                promotion=promotion,
                artifact_root=tmp_path / "datasets",
            )
            assert rerun.uplift_dataset_version_id == dataset_record.uplift_dataset_version_id

            records = []
            for approach in ("two_model", "transformed_outcome"):
                record = await train_uplift_model(
                    repository,
                    uplift_dataset_version_id=dataset.uplift_dataset_version_id,
                    approach=approach,
                    configuration=UpliftModelConfiguration(n_estimators=10, max_depth=2),
                    artifact_root=tmp_path / "models",
                )
                assert record.training_status is TrainingStatus.COMPLETED
                assert record.split_configuration["test_access"] is False
                records.append(record)
            selected = records[0]
            report = await evaluate_uplift_model(
                repository,
                model_version_id=selected.model_version_id,
                evaluated_split="validation",
                output_root=Path("artifacts/evaluations/uplift"),
            )
            assert report["test_access"] is False
            assert "qini_coefficient" in report
            with pytest.raises(ValueError, match="TEST is locked"):
                await evaluate_uplift_model(
                    repository,
                    model_version_id=selected.model_version_id,
                    evaluated_split="test",
                    output_root=tmp_path / "evaluations",
                )
            policy = await build_targeting_policy(
                repository,
                model_version_id=selected.model_version_id,
                configuration=PolicyConfiguration(
                    "profit", maximum_target_fraction=0.5, maximum_budget=100
                ),
                artifact_root=tmp_path / "policies",
            )
            assert policy.status is TrainingStatus.COMPLETED
            assert "estimated_discount_cost_ipw" in policy.summary
            comparison = await compare_policies(repository, selected.model_version_id)
            assert {
                "highest_propensity",
                "highest_estimated_uplift",
                "highest_incremental_profit",
                "offer_to_all",
                "no_promotion",
            }.issubset(comparison["policies"])
            tuning = await tune_uplift_models(
                repository,
                uplift_dataset_version_id=dataset.uplift_dataset_version_id,
                artifact_root=tmp_path / "tuning",
                model_artifact_root=tmp_path / "tuned-models",
            )
            assert tuning["test_access"] is False
            assert tuning["hidden_truth_used_for_selection"] is False
            assert len(tuning["trials"]) == 4

        with TestClient(create_app(service_settings)) as client:
            assert client.get("/uplift-datasets").status_code == 200
            assert (
                client.get(f"/uplift-datasets/{dataset.uplift_dataset_version_id}").status_code
                == 200
            )
            assert client.get("/uplift-models").status_code == 200
            assert client.get(f"/uplift-models/{selected.model_version_id}").status_code == 200
            assert (
                client.get(f"/uplift-models/{selected.model_version_id}/metrics").status_code == 200
            )
            assert (
                client.get(f"/uplift-models/{selected.model_version_id}/deciles").status_code == 200
            )
            context = dataset.rows_for("validation")[0].context_id
            response = client.get(f"/uplift-models/{selected.model_version_id}/contexts/{context}")
            assert response.status_code == 200
            assert response.json()["synthetic"] is True
            assert client.get("/targeting-policies").status_code == 200
            assert (
                client.get(f"/targeting-policies/{policy.targeting_policy_version_id}").status_code
                == 200
            )
            policy_path = Path(policy.artifact_path or "") / "policy.json"
            policy_bytes = policy_path.read_bytes()
            policy_path.write_bytes(policy_bytes + b"corrupt")
            assert (
                client.get(f"/targeting-policies/{policy.targeting_policy_version_id}").status_code
                == 409
            )
            policy_path.write_bytes(policy_bytes)

            manifest_path = Path(selected.artifact_path or "") / "manifest.json"
            original = manifest_path.read_bytes()
            manifest_path.write_bytes(original + b"corrupt")
            assert client.get(f"/uplift-models/{selected.model_version_id}").status_code == 409
            manifest_path.write_bytes(original)
    finally:
        await database.dispose()


@pytest.mark.integration
async def test_uplift_migration_downgrade_and_upgrade(service_settings: Settings) -> None:
    del service_settings
    downgrade = subprocess.run(
        ["alembic", "downgrade", "20260722_0007"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert downgrade.returncode == 0, downgrade.stderr
    upgrade = subprocess.run(
        ["alembic", "upgrade", "head"], check=False, capture_output=True, text=True
    )
    assert upgrade.returncode == 0, upgrade.stderr

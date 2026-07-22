"""Create a rerunnable, artifact-volume-backed synthetic load-test experiment."""

import asyncio
import json
from pathlib import Path

from nudgeiq.database.session import Database
from nudgeiq.experiments.schemas import ExperimentConfiguration, VariantConfiguration
from nudgeiq.experiments.service import create_experiment, transition_experiment
from nudgeiq.models.experiments import ExperimentStatus
from nudgeiq.models.operations import ShadowDeploymentStatus
from nudgeiq.models.recommendation import TrainingStatus
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.recommendation.schemas import EligibilityPolicy
from nudgeiq.recommendation.service import model_version_id, train_from_persisted_split
from nudgeiq.repositories.data import DataRepository
from nudgeiq.repositories.experiments import ExperimentRepository
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.retrieval.service import create_retrieval_configuration, retrieval_configuration_id
from nudgeiq.settings import get_settings
from nudgeiq.shadow.schemas import ShadowDeploymentConfiguration
from nudgeiq.shadow.service import create_shadow_deployment, transition_shadow_deployment


async def setup() -> dict[str, str]:
    settings = get_settings()
    database = Database(settings.database_url)
    try:
        async with database.session_factory() as session:
            data = DataRepository(session)
            datasets = [
                item
                for item in await data.list_datasets()
                if item.configuration.get("synthetic_fixture") is True
            ]
            if not datasets:
                raise ValueError("ingest and split the deterministic synthetic fixture first")
            dataset = datasets[0]
            models = RecommendationRepository(session)
            training = await models.load_training_data(dataset.dataset_version_id)
            model_configuration = {"half_life_days": 30.0, "min_interactions": 1}
            code_version = "m8-sustained-load-v1"
            model_id = model_version_id(
                "popularity",
                dataset.dataset_version_id,
                training.maximum_timestamp,
                model_configuration,
                {"load_verification": True},
                code_version,
            )
            model = await models.get_model(model_id)
            if model is None:
                model = await train_from_persisted_split(
                    models,
                    kind="popularity",
                    dataset_version_id=dataset.dataset_version_id,
                    configuration=model_configuration,
                    artifact_root=Path("artifacts/load-verification/models"),
                    eligibility_configuration={"load_verification": True},
                    code_version=code_version,
                )
            if model.training_status is not TrainingStatus.COMPLETED or not model.artifact_path:
                raise ValueError("load-verification model is not complete")
            retrieval_config = {
                "budgets": {"popularity": 20},
                "normalization": "reciprocal_rank",
                "eligibility": {
                    "exclude_inactive": True,
                    "exclude_purchased": False,
                    "exclude_all_interacted": False,
                    "exclusions": [],
                },
            }
            retrieval_id = retrieval_configuration_id(
                dataset.dataset_version_id,
                {"popularity": model.model_version_id},
                retrieval_config,
            )
            retrieval = await models.get_retrieval_configuration(retrieval_id)
            if retrieval is None:
                retrieval = await create_retrieval_configuration(
                    models,
                    name="m8-sustained-load",
                    dataset_version_id=dataset.dataset_version_id,
                    source_model_versions={"popularity": model.model_version_id},
                    budgets={"popularity": 20},
                    artifact_root=Path("artifacts/load-verification/retrieval"),
                    eligibility=EligibilityPolicy(exclude_purchased=False),
                )
            shadow_config = {
                **retrieval_config,
                "budgets": {"popularity": 19},
            }
            shadow_retrieval_id = retrieval_configuration_id(
                dataset.dataset_version_id,
                {"popularity": model.model_version_id},
                shadow_config,
            )
            shadow_retrieval = await models.get_retrieval_configuration(shadow_retrieval_id)
            if shadow_retrieval is None:
                shadow_retrieval = await create_retrieval_configuration(
                    models,
                    name="m8-sustained-load-shadow",
                    dataset_version_id=dataset.dataset_version_id,
                    source_model_versions={"popularity": model.model_version_id},
                    budgets={"popularity": 19},
                    artifact_root=Path("artifacts/load-verification/retrieval"),
                    eligibility=EligibilityPolicy(exclude_purchased=False),
                )
            operations = MonitoringRepository(session)
            shadow = await create_shadow_deployment(
                operations,
                models,
                ShadowDeploymentConfiguration(
                    model_family="retrieval",
                    active_model_version=model.model_version_id,
                    shadow_model_version=model.model_version_id,
                    active_retrieval_configuration=retrieval.retrieval_configuration_id,
                    shadow_retrieval_configuration=shadow_retrieval.retrieval_configuration_id,
                    traffic_percentage=100.0,
                    eligibility={"exclude_purchased": False},
                    configuration={"measurement_source": "synthetic load verification"},
                ),
            )
            if shadow.status == ShadowDeploymentStatus.DRAFT.value:
                shadow = await transition_shadow_deployment(
                    operations, shadow.shadow_deployment_id, ShadowDeploymentStatus.ACTIVE
                )
            experiments = ExperimentRepository(session)
            experiment = await create_experiment(
                experiments,
                models,
                ExperimentConfiguration(
                    experiment_id="m8-sustained-load-synthetic",
                    name="Milestone 8 sustained load verification",
                    assignment_salt="m8-sustained-load-v1",
                    primary_metric="conversion_rate",
                    source="synthetic-load-verification",
                    metadata={
                        "synthetic_fixture": True,
                        "capacity_certification": False,
                    },
                    variants=[
                        VariantConfiguration(
                            name="control",
                            allocation_basis_points=5_000,
                            is_control=True,
                            retrieval_configuration_id=retrieval.retrieval_configuration_id,
                        ),
                        VariantConfiguration(
                            name="treatment",
                            allocation_basis_points=5_000,
                            retrieval_configuration_id=retrieval.retrieval_configuration_id,
                        ),
                    ],
                ),
            )
            if experiment.status is ExperimentStatus.DRAFT:
                experiment = await transition_experiment(
                    experiments, models, experiment.experiment_id, ExperimentStatus.ACTIVE
                )
            elif experiment.status is not ExperimentStatus.ACTIVE:
                raise ValueError(f"load experiment is not active: {experiment.status}")
            return {
                "dataset_version_id": dataset.dataset_version_id,
                "model_version_id": model.model_version_id,
                "retrieval_configuration_id": retrieval.retrieval_configuration_id,
                "experiment_id": experiment.experiment_id,
                "shadow_deployment_id": shadow.shadow_deployment_id,
                "user_id": "1",
                "second_user_id": "2",
                "item_id": "1",
                "measurement_source": "deterministic synthetic fixture",
            }
    finally:
        await database.dispose()


if __name__ == "__main__":
    try:
        print(json.dumps(asyncio.run(setup()), indent=2, sort_keys=True))
    except Exception as error:
        print(json.dumps({"status": "failed", "error": str(error)}))
        raise SystemExit(1) from error

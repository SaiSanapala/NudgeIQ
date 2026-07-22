"""Explicit Prefect workflows; schedules remain disabled until deliberately served."""

import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from prefect import flow, task

from nudgeiq.database.session import Database
from nudgeiq.models.operations import RunStatus
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.pipelines.retraining import retraining_evaluation
from nudgeiq.pipelines.service import record_pipeline_run
from nudgeiq.repositories.data import DataRepository
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.settings import get_settings


async def _begin_pipeline(module: str, arguments: list[str]) -> tuple[str, dict[str, Any] | None]:
    settings = get_settings()
    database = Database(settings.database_url)
    try:
        async with database.session_factory() as session:
            repository = MonitoringRepository(session)
            run = await record_pipeline_run(
                repository,
                name=module,
                trigger="prefect",
                configuration={"arguments": arguments},
            )
            if run.status == RunStatus.COMPLETED.value:
                return run.pipeline_run_id, run.result
            if run.status == RunStatus.RUNNING.value:
                raise RuntimeError(f"pipeline is already running: {run.pipeline_run_id}")
            run.status = RunStatus.RUNNING.value
            run.started_at = datetime.now(UTC)
            run.completed_at = None
            run.error_message = None
            await repository.commit()
            return run.pipeline_run_id, None
    finally:
        await database.dispose()


async def _finish_pipeline(
    identifier: str, status: RunStatus, result: dict[str, Any], error: str | None = None
) -> None:
    settings = get_settings()
    database = Database(settings.database_url)
    try:
        async with database.session_factory() as session:
            repository = MonitoringRepository(session)
            run = await repository.get_pipeline_run(identifier)
            if run is None:
                raise RuntimeError(f"pipeline registry row disappeared: {identifier}")
            run.status = status.value
            run.result = result
            run.error_message = error[:2000] if error else None
            run.completed_at = datetime.now(UTC)
            await repository.commit()
    finally:
        await database.dispose()


@task(name="nudgeiq-cli", retries=0, timeout_seconds=7200)
def run_cli(module: str, arguments: list[str]) -> dict[str, Any]:
    import asyncio

    identifier, cached = asyncio.run(_begin_pipeline(module, arguments))
    if cached is not None:
        return {**cached, "pipeline_run_id": identifier, "cached": True}
    completed = subprocess.run(
        [sys.executable, "-m", module, *arguments], check=False, capture_output=True, text=True
    )
    if completed.returncode:
        message = completed.stderr[-2000:] or completed.stdout[-2000:]
        asyncio.run(
            _finish_pipeline(
                identifier,
                RunStatus.FAILED,
                {"module": module, "arguments": arguments, "returncode": completed.returncode},
                message,
            )
        )
        raise RuntimeError(message)
    result = {
        "module": module,
        "arguments": arguments,
        "stdout": completed.stdout[-12000:],
        "returncode": completed.returncode,
    }
    asyncio.run(_finish_pipeline(identifier, RunStatus.COMPLETED, result))
    return {**result, "pipeline_run_id": identifier, "cached": False}


@flow(name="dataset-ingestion-validation")
def dataset_ingestion_flow(arguments: list[str]) -> dict[str, Any]:
    return run_cli("nudgeiq.data.cli", arguments)


@flow(name="temporal-split-generation")
def temporal_split_flow(arguments: list[str]) -> dict[str, Any]:
    return run_cli("nudgeiq.data.cli", arguments)


@flow(name="baseline-model-training")
def baseline_training_flow(arguments: list[str]) -> dict[str, Any]:
    return run_cli("nudgeiq.recommendation.cli", arguments)


@flow(name="als-training-tuning")
def als_training_flow(arguments: list[str]) -> dict[str, Any]:
    return run_cli("nudgeiq.recommendation.cli", arguments)


@flow(name="retrieval-evaluation")
def retrieval_evaluation_flow(arguments: list[str]) -> dict[str, Any]:
    return run_cli("nudgeiq.retrieval.cli", arguments)


@flow(name="ranking-dataset-construction")
def ranking_dataset_flow(arguments: list[str]) -> dict[str, Any]:
    return run_cli("nudgeiq.ranking.cli", arguments)


@flow(name="ranker-training-tuning")
def ranker_training_flow(arguments: list[str]) -> dict[str, Any]:
    return run_cli("nudgeiq.ranking.cli", arguments)


@flow(name="uplift-dataset-simulation")
def uplift_dataset_flow(arguments: list[str]) -> dict[str, Any]:
    return run_cli("nudgeiq.uplift.cli", arguments)


@flow(name="uplift-model-tuning")
def uplift_training_flow(arguments: list[str]) -> dict[str, Any]:
    return run_cli("nudgeiq.uplift.cli", arguments)


@flow(name="targeting-policy-construction")
def policy_flow(arguments: list[str]) -> dict[str, Any]:
    return run_cli("nudgeiq.uplift.cli", arguments)


@flow(name="experiment-analysis")
def experiment_analysis_flow(arguments: list[str]) -> dict[str, Any]:
    return run_cli("nudgeiq.experiments.cli", arguments)


@flow(name="monitoring")
def monitoring_flow(arguments: list[str]) -> dict[str, Any]:
    return run_cli("nudgeiq.monitoring.cli", arguments)


@flow(name="drift-detection")
def drift_flow(arguments: list[str]) -> dict[str, Any]:
    return run_cli("nudgeiq.monitoring.cli", arguments)


@flow(name="candidate-retraining-evaluation")
def retraining_evaluation_flow(
    model_family: str,
    source_dataset_version: str | None = None,
    incumbent_model_version: str | None = None,
    configuration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Top-level retrieval retraining flow; validation-only and never auto-activating."""
    import asyncio

    async def execute() -> dict[str, Any]:
        settings = get_settings()
        database = Database(settings.database_url)
        try:
            async with database.session_factory() as session:
                run = await retraining_evaluation(
                    MonitoringRepository(session),
                    RecommendationRepository(session),
                    DataRepository(session),
                    model_family=model_family,
                    source_dataset_version=source_dataset_version,
                    incumbent_model_version=incumbent_model_version,
                    configuration=configuration or {},
                    artifact_root=Path("artifacts/pipelines"),
                    mlflow_tracking_uri=settings.mlflow_tracking_uri,
                )
                return {
                    "pipeline_run_id": run.pipeline_run_id,
                    "status": run.status,
                    "result": run.result,
                }
        finally:
            await database.dispose()

    return asyncio.run(execute())


@flow(name="shadow-model-evaluation")
def shadow_evaluation_flow(arguments: list[str]) -> dict[str, Any]:
    return run_cli("nudgeiq.pipelines.cli", arguments)


FLOW_INVENTORY = (
    dataset_ingestion_flow,
    temporal_split_flow,
    baseline_training_flow,
    als_training_flow,
    retrieval_evaluation_flow,
    ranking_dataset_flow,
    ranker_training_flow,
    uplift_dataset_flow,
    uplift_training_flow,
    policy_flow,
    experiment_analysis_flow,
    monitoring_flow,
    drift_flow,
    retraining_evaluation_flow,
    shadow_evaluation_flow,
)

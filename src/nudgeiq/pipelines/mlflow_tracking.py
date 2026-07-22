"""Non-authoritative MLflow linkage for checksummed NudgeIQ artifacts."""

import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import urlopen

import mlflow
from mlflow import MlflowClient

from nudgeiq.models.recommendation import TrainingStatus
from nudgeiq.recommendation.artifacts import load_model, sha256_file
from nudgeiq.repositories.recommendation import RecommendationRepository


def registered_model_name(model_family: str) -> str:
    namespace = os.getenv("NUDGEIQ_REGISTRY_NAMESPACE", "").strip()
    return f"{namespace + '-' if namespace else ''}nudgeiq-{model_family}"


def track_artifact_manifest(
    *,
    tracking_uri: str,
    experiment_name: str,
    model_version_id: str,
    model_family: str,
    artifact_path: Path,
    parameters: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str],
    register: bool = False,
    alias: str = "candidate",
    linkage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    mlflow.set_tracking_uri(tracking_uri)
    namespace = os.getenv("NUDGEIQ_REGISTRY_NAMESPACE", "").strip()
    mlflow.set_experiment(f"{namespace + '-' if namespace else ''}{experiment_name}")
    with mlflow.start_run(run_name=model_version_id) as run:
        mlflow.log_params({key: str(value)[:500] for key, value in parameters.items()})
        mlflow.log_metrics(metrics)
        manifest_checksum = sha256_file(artifact_path / "manifest.json")
        identity = {
            "postgresql_model_version_id": model_version_id,
            "nudgeiq_model_version": model_version_id,
            "model_family": model_family,
            "artifact_path": str(artifact_path),
            "artifact_manifest_checksum": manifest_checksum,
            **{key: str(value) for key, value in (linkage or {}).items() if value is not None},
        }
        mlflow.set_tags({**identity, **tags})
        mlflow.log_artifact(str(artifact_path / "manifest.json"), artifact_path="nudgeiq-manifest")
        result: dict[str, Any] = {
            "status": "tracked",
            "run_id": run.info.run_id,
            "registered_model_version": None,
            "alias": None,
        }
        if register:
            mlflow.log_artifacts(str(artifact_path), artifact_path="nudgeiq-model-artifact")
            client = MlflowClient()
            registered_name = registered_model_name(model_family)
            try:
                client.create_registered_model(registered_name)
            except Exception as error:
                if "already exists" not in str(error).lower():
                    raise
            version = client.create_model_version(
                registered_name,
                f"runs:/{run.info.run_id}/nudgeiq-model-artifact",
                run.info.run_id,
            )
            client.set_registered_model_alias(registered_name, alias, version.version)
            result.update(
                {
                    "registered_model_version": version.version,
                    "alias": alias,
                    "registered_model": registered_name,
                }
            )
        return result


async def validate_mlflow_alias(
    models: RecommendationRepository,
    *,
    tracking_uri: str,
    registered_model: str,
    alias: str,
    expected_family: str | None = None,
    expected_dataset_version: str | None = None,
) -> dict[str, Any]:
    """Resolve MLflow identity but authorize it only through PostgreSQL and local checksums."""
    client = MlflowClient(tracking_uri)
    version = client.get_model_version_by_alias(registered_model, alias)
    if not version.run_id:
        raise ValueError("MLflow alias has no tracking run")
    run = client.get_run(version.run_id)
    tags = dict(run.data.tags)
    identifier = tags.get("postgresql_model_version_id") or tags.get("nudgeiq_model_version")
    if not identifier:
        raise ValueError("MLflow alias has no PostgreSQL model linkage")
    model = await models.get_model(identifier)
    if not model or model.training_status is not TrainingStatus.COMPLETED:
        raise ValueError("MLflow alias points to a missing or incomplete PostgreSQL model")
    if expected_family and tags.get("model_family") != expected_family:
        raise ValueError("MLflow alias model-family mismatch")
    if expected_dataset_version and model.dataset_version_id != expected_dataset_version:
        raise ValueError("MLflow alias dataset-version mismatch")
    if not model.artifact_path:
        raise ValueError("MLflow alias PostgreSQL artifact is unavailable")
    _, manifest = load_model(model.artifact_path)
    if manifest["manifest_checksum"] != model.artifact_checksum:
        raise ValueError("MLflow alias PostgreSQL artifact checksum mismatch")
    tagged_checksum = tags.get("artifact_manifest_checksum")
    if tagged_checksum and tagged_checksum != model.artifact_checksum:
        raise ValueError("MLflow and PostgreSQL artifact checksums differ")
    return {
        "status": "healthy",
        "alias": alias,
        "registered_model_version": version.version,
        "run_id": version.run_id,
        "model_version_id": identifier,
        "dataset_version_id": model.dataset_version_id,
        "artifact_checksum": model.artifact_checksum,
    }


def safe_track(**kwargs: Any) -> dict[str, Any]:
    try:
        tracking_uri = str(kwargs.get("tracking_uri", ""))
        if urlparse(tracking_uri).scheme in {"http", "https"}:
            health_url = f"{tracking_uri.rstrip('/')}/health"
            with urlopen(health_url, timeout=2):  # noqa: S310 - operator-configured endpoint.
                pass
        return track_artifact_manifest(**kwargs)
    except Exception as error:
        return {"status": "warning", "error": str(error)[:1000], "run_id": None}

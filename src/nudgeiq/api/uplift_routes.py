"""Read-only administration endpoints for synthetic uplift and targeting artifacts."""

import json
from pathlib import Path
from typing import Any, cast

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from nudgeiq.database.session import get_db_session
from nudgeiq.recommendation.artifacts import ArtifactError, load_model, sha256_file
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.uplift.artifacts import load_uplift_dataset

router = APIRouter(tags=["uplift"])


@router.get("/uplift-datasets")
async def list_uplift_datasets(
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    return [
        {
            "uplift_dataset_version_id": record.uplift_dataset_version_id,
            "dataset_version_id": record.dataset_version_id,
            "simulation_version": record.simulation_version,
            "status": record.status,
            "summary": record.summary,
            "synthetic": True,
        }
        for record in await RecommendationRepository(session).list_uplift_datasets()
    ]


@router.get("/uplift-datasets/{version}")
async def get_uplift_dataset(
    version: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    record = await RecommendationRepository(session).get_uplift_dataset(version)
    if not record:
        raise HTTPException(404, "Uplift dataset not found")
    if not record.artifact_path:
        raise HTTPException(409, "Uplift dataset artifact is unavailable")
    try:
        _, manifest = load_uplift_dataset(Path(record.artifact_path))
        if manifest["manifest_checksum"] != record.artifact_checksum:
            raise ArtifactError("uplift dataset registry checksum mismatch")
    except ArtifactError as error:
        raise HTTPException(409, str(error)) from error
    return {
        "uplift_dataset_version_id": version,
        "dataset_version_id": record.dataset_version_id,
        "configuration": record.configuration,
        "summary": record.summary,
        "manifest": manifest,
        "synthetic": True,
    }


@router.get("/uplift-models")
async def list_uplift_models(
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    return [
        {
            "model_version_id": record.model_version_id,
            "model_name": record.model_name,
            "dataset_version_id": record.dataset_version_id,
            "status": record.training_status,
            "configuration": record.configuration,
            "synthetic": True,
        }
        for record in await RecommendationRepository(session).list_models()
        if record.model_type == "uplift"
    ]


async def _model(repository: RecommendationRepository, version: str) -> Any:
    record = await repository.get_model(version)
    if not record or record.model_type != "uplift":
        raise HTTPException(404, "Uplift model not found")
    return record


@router.get("/uplift-models/{version}")
async def get_uplift_model(
    version: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    record = await _model(RecommendationRepository(session), version)
    if record.artifact_path:
        try:
            _, manifest = load_model(record.artifact_path)
            if manifest["manifest_checksum"] != record.artifact_checksum:
                raise ArtifactError("uplift model registry checksum mismatch")
        except ArtifactError as error:
            raise HTTPException(409, str(error)) from error
    return {
        "model_version_id": record.model_version_id,
        "dataset_version_id": record.dataset_version_id,
        "configuration": record.configuration,
        "status": record.training_status,
        "synthetic": True,
    }


@router.get("/uplift-models/{version}/metrics")
async def uplift_metrics(
    version: str, session: AsyncSession = Depends(get_db_session)
) -> list[dict[str, Any]]:
    repository = RecommendationRepository(session)
    await _model(repository, version)
    return [
        {
            "metric": result.metric_name,
            "value": float(result.metric_value),
            "sample_size": result.sample_size,
            "configuration": result.evaluation_configuration,
        }
        for result in await repository.list_evaluations()
        if result.model_version_id == version
    ]


def _evaluation_file(record: Any) -> dict[str, Any]:
    path = (
        Path("artifacts/evaluations/uplift")
        / record.model_version_id
        / "validation"
        / "metrics.json"
    )
    if not path.is_file():
        raise HTTPException(404, "Uplift evaluation artifact not found")
    try:
        return cast(dict[str, Any], json.loads(path.read_text()))
    except json.JSONDecodeError as error:
        raise HTTPException(409, "Uplift evaluation artifact is corrupt") from error


@router.get("/uplift-models/{version}/deciles")
async def uplift_deciles(
    version: str, session: AsyncSession = Depends(get_db_session)
) -> list[dict[str, Any]]:
    record = await _model(RecommendationRepository(session), version)
    return cast(list[dict[str, Any]], _evaluation_file(record)["deciles"])


@router.get("/uplift-models/{version}/curves")
async def uplift_curves(
    version: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    record = await _model(RecommendationRepository(session), version)
    return cast(dict[str, Any], _evaluation_file(record)["curve"])


@router.get("/uplift-models/{version}/contexts/{context_id}")
async def inspect_context(
    version: str, context_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    repository = RecommendationRepository(session)
    record = await _model(repository, version)
    if not record.artifact_path:
        raise HTTPException(409, "Uplift model artifact is unavailable")
    dataset_record = await repository.get_uplift_dataset(
        record.configuration["uplift_dataset_version_id"]
    )
    if not dataset_record or not dataset_record.artifact_path:
        raise HTTPException(409, "Uplift dataset artifact is unavailable")
    try:
        model: Any
        model, manifest = load_model(record.artifact_path)
        if manifest["manifest_checksum"] != record.artifact_checksum:
            raise ArtifactError("uplift model registry checksum mismatch")
        dataset, _ = load_uplift_dataset(Path(dataset_record.artifact_path))
    except ArtifactError as error:
        raise HTTPException(409, str(error)) from error
    rows = tuple(row for row in dataset.rows if row.context_id == context_id)
    if not rows:
        raise HTTPException(404, "Promotion context not found")
    return {
        "model_version_id": version,
        "context_id": context_id,
        "estimated_uplift": float(model.predict_uplift(rows)[0]),
        "predicted_treated_purchase_probability": float(model.predict_treated(rows)[0]),
        "predicted_purchase_propensity": float(model.predict_propensity(rows)[0]),
        "synthetic": True,
    }


@router.get("/targeting-policies")
async def list_targeting_policies(
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    return [
        {
            "targeting_policy_version_id": record.targeting_policy_version_id,
            "model_version_id": record.model_version_id,
            "configuration": record.configuration,
            "metrics": record.summary,
            "status": record.status,
            "synthetic": True,
        }
        for record in await RecommendationRepository(session).list_targeting_policies()
    ]


@router.get("/targeting-policies/{version}")
async def get_targeting_policy(
    version: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    record = await RecommendationRepository(session).get_targeting_policy(version)
    if not record:
        raise HTTPException(404, "Targeting policy not found")
    if not record.artifact_path:
        raise HTTPException(409, "Targeting policy artifact is unavailable")
    manifest_path = Path(record.artifact_path) / "manifest.json"
    if not manifest_path.is_file() or sha256_file(manifest_path) != record.artifact_checksum:
        raise HTTPException(409, "Targeting policy artifact checksum failed")
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as error:
        raise HTTPException(409, "Targeting policy manifest is corrupt") from error
    for name, expected in manifest.get("files", {}).items():
        artifact_file = Path(record.artifact_path) / name
        if not artifact_file.is_file() or sha256_file(artifact_file) != expected:
            raise HTTPException(409, "Targeting policy file checksum failed")
    return {
        "targeting_policy_version_id": version,
        "model_version_id": record.model_version_id,
        "configuration": record.configuration,
        "metrics": record.summary,
        "synthetic": True,
    }


@router.get("/targeting-policies/{version}/metrics")
async def targeting_policy_metrics(
    version: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    return cast(dict[str, Any], (await get_targeting_policy(version, session))["metrics"])

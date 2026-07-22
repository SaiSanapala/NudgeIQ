"""Read-only administration and development inspection for offline baselines."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from nudgeiq.database.session import get_db_session
from nudgeiq.models.recommendation import ModelVersion
from nudgeiq.recommendation.artifacts import ArtifactError, load_model
from nudgeiq.repositories.recommendation import RecommendationRepository

router = APIRouter(tags=["recommendation-models"])


def _model(record: Any) -> dict[str, Any]:
    return {
        "model_version_id": record.model_version_id,
        "model_name": record.model_name,
        "algorithm": record.algorithm,
        "dataset_version_id": record.dataset_version_id,
        "status": record.training_status,
        "artifact_path": record.artifact_path,
        "artifact_checksum": record.artifact_checksum,
        "configuration": record.configuration,
        "split_configuration": record.split_configuration,
        "training_event_count": record.training_event_count,
        "training_user_count": record.training_user_count,
        "training_item_count": record.training_item_count,
        "schema_version": record.schema_version,
        "created_at": record.created_at,
    }


async def _required_model(
    repository: RecommendationRepository, model_version_id: str
) -> ModelVersion:
    record = await repository.get_model(model_version_id)
    if record is None:
        raise HTTPException(404, "Model version not found")
    return record


@router.get("/models")
async def list_models(session: AsyncSession = Depends(get_db_session)) -> list[dict[str, Any]]:
    return [_model(record) for record in await RecommendationRepository(session).list_models()]


@router.get("/models/{model_version_id}")
async def get_model(
    model_version_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    return _model(await _required_model(RecommendationRepository(session), model_version_id))


@router.get("/models/{model_version_id}/metrics")
async def model_metrics(
    model_version_id: str, session: AsyncSession = Depends(get_db_session)
) -> list[dict[str, Any]]:
    repository = RecommendationRepository(session)
    await _required_model(repository, model_version_id)
    results = await repository.list_evaluations()
    return [
        {
            "metric_name": result.metric_name,
            "k": result.metric_k,
            "value": float(result.metric_value),
            "segment": result.user_segment,
            "sample_size": result.sample_size,
            "configuration": result.evaluation_configuration,
        }
        for result in results
        if result.model_version_id == model_version_id
    ]


@router.get("/evaluations")
async def evaluations(session: AsyncSession = Depends(get_db_session)) -> list[dict[str, Any]]:
    return [
        {
            "evaluation_id": result.evaluation_id,
            "model_version_id": result.model_version_id,
            "dataset_version_id": result.dataset_version_id,
            "split": result.evaluated_split,
            "metric": result.metric_name,
            "k": result.metric_k,
            "value": float(result.metric_value),
            "segment": result.user_segment,
            "sample_size": result.sample_size,
            "configuration": result.evaluation_configuration,
        }
        for result in await RecommendationRepository(session).list_evaluations()
    ]


@router.get("/evaluations/compare")
async def compare_evaluations(
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    return await evaluations(session)


@router.get("/models/{model_version_id}/recommendations/{user_id}")
async def inspect_recommendations(
    model_version_id: str,
    user_id: str,
    limit: int = Query(10, ge=1, le=100),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    record = await _required_model(RecommendationRepository(session), model_version_id)
    if record.training_status.value != "completed" or not record.artifact_path:
        raise HTTPException(409, "Model artifact is unavailable")
    try:
        model: Any
        model, manifest = load_model(record.artifact_path)
    except ArtifactError as error:
        raise HTTPException(409, str(error)) from error
    if manifest.get("manifest_checksum") != record.artifact_checksum:
        raise HTTPException(409, "Artifact manifest checksum does not match model registry")
    if manifest.get("dataset_version_id") != record.dataset_version_id:
        raise HTTPException(409, "Artifact dataset version does not match model registry")
    recommendations = model.recommend(user_id, limit)
    return {
        "model_version_id": record.model_version_id,
        "dataset_version_id": record.dataset_version_id,
        "user_id": user_id,
        "recommendations": recommendations,
    }

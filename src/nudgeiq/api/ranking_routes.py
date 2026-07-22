"""Read-only ranking dataset and LambdaMART inspection endpoints."""

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from nudgeiq.database.session import get_db_session
from nudgeiq.ranking.artifacts import load_ranking_dataset
from nudgeiq.ranking.model import LambdaMARTRanker
from nudgeiq.recommendation.artifacts import ArtifactError, load_model
from nudgeiq.repositories.recommendation import RecommendationRepository

router = APIRouter(tags=["ranking"])


def _dataset(record: Any) -> dict[str, Any]:
    return {
        "ranking_dataset_version_id": record.ranking_dataset_version_id,
        "dataset_version_id": record.dataset_version_id,
        "retrieval_configuration_id": record.retrieval_configuration_id,
        "feature_set_version": record.feature_set_version,
        "artifact_path": record.artifact_path,
        "artifact_checksum": record.artifact_checksum,
        "configuration": record.configuration,
        "summary": record.summary,
        "status": record.status,
        "created_at": record.created_at,
    }


@router.get("/ranking-datasets")
async def list_ranking_datasets(
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    return [
        _dataset(record)
        for record in await RecommendationRepository(session).list_ranking_datasets()
    ]


@router.get("/ranking-datasets/{version}")
async def get_ranking_dataset(
    version: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    record = await RecommendationRepository(session).get_ranking_dataset(version)
    if record is None:
        raise HTTPException(404, "Ranking dataset not found")
    if record.artifact_path:
        try:
            _, manifest = load_ranking_dataset(Path(record.artifact_path))
            if manifest["manifest_checksum"] != record.artifact_checksum:
                raise ArtifactError("ranking dataset registry checksum mismatch")
        except ArtifactError as error:
            raise HTTPException(409, str(error)) from error
    return _dataset(record)


@router.get("/ranking-models")
async def list_ranking_models(
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    records = await RecommendationRepository(session).list_models()
    return [
        {
            "model_version_id": record.model_version_id,
            "dataset_version_id": record.dataset_version_id,
            "status": record.training_status,
            "artifact_checksum": record.artifact_checksum,
            "configuration": record.configuration,
        }
        for record in records
        if record.model_type == "learning_to_rank"
    ]


async def _ranker_record(repository: RecommendationRepository, version: str) -> Any:
    record = await repository.get_model(version)
    if record is None or record.model_type != "learning_to_rank":
        raise HTTPException(404, "Ranking model not found")
    return record


@router.get("/ranking-models/{version}")
async def get_ranking_model(
    version: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    record = await _ranker_record(RecommendationRepository(session), version)
    return {
        "model_version_id": record.model_version_id,
        "dataset_version_id": record.dataset_version_id,
        "status": record.training_status,
        "artifact_path": record.artifact_path,
        "artifact_checksum": record.artifact_checksum,
        "configuration": record.configuration,
        "schema_version": record.schema_version,
    }


@router.get("/ranking-models/{version}/metrics")
async def ranking_model_metrics(
    version: str, session: AsyncSession = Depends(get_db_session)
) -> list[dict[str, Any]]:
    repository = RecommendationRepository(session)
    await _ranker_record(repository, version)
    return [
        {
            "metric": result.metric_name,
            "k": result.metric_k,
            "value": float(result.metric_value),
            "segment": result.user_segment,
            "sample_size": result.sample_size,
            "configuration": result.evaluation_configuration,
        }
        for result in await repository.list_evaluations()
        if result.model_version_id == version
    ]


@router.get("/ranking-models/{version}/features")
async def ranking_model_features(
    version: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    record = await _ranker_record(RecommendationRepository(session), version)
    if not record.artifact_path:
        raise HTTPException(409, "Ranking model artifact is unavailable")
    try:
        model, manifest = load_model(record.artifact_path, LambdaMARTRanker)
        if manifest["manifest_checksum"] != record.artifact_checksum:
            raise ArtifactError("ranker registry checksum mismatch")
        return {
            "model_version_id": version,
            "feature_order": model.feature_order,
            "feature_importance": model.feature_importance(),
        }
    except ArtifactError as error:
        raise HTTPException(409, str(error)) from error


@router.get("/ranking-models/{version}/recommendations/{user_id}")
async def ranking_recommendations(
    version: str,
    user_id: str,
    limit: int = Query(10, ge=1, le=100),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    repository = RecommendationRepository(session)
    record = await _ranker_record(repository, version)
    if not record.artifact_path:
        raise HTTPException(409, "Ranking model artifact is unavailable")
    dataset_record = await repository.get_ranking_dataset(
        record.configuration["ranking_dataset_version_id"]
    )
    if dataset_record is None or not dataset_record.artifact_path:
        raise HTTPException(409, "Ranking dataset artifact is unavailable")
    try:
        model, manifest = load_model(record.artifact_path, LambdaMARTRanker)
        if manifest["manifest_checksum"] != record.artifact_checksum:
            raise ArtifactError("ranker registry checksum mismatch")
        dataset, dataset_manifest = load_ranking_dataset(Path(dataset_record.artifact_path))
        if dataset_manifest["manifest_checksum"] != dataset_record.artifact_checksum:
            raise ArtifactError("ranking dataset registry checksum mismatch")
    except ArtifactError as error:
        raise HTTPException(409, str(error)) from error
    rows = [row for row in dataset.rows_for("validation") if row.user_id == user_id]
    if not rows:
        raise HTTPException(404, "User has no validation ranking context")
    predictions = model.predict(rows)
    ordered = sorted(
        zip(rows, predictions, strict=True), key=lambda pair: (-float(pair[1]), pair[0].item_id)
    )[:limit]
    return {
        "model_version_id": version,
        "dataset_version_id": record.dataset_version_id,
        "ranking_dataset_version_id": dataset_record.ranking_dataset_version_id,
        "retrieval_configuration_id": dataset.retrieval_configuration_id,
        "feature_set_version": dataset.feature_set_version,
        "user_id": user_id,
        "score_semantics": "relative ranking score; not a probability",
        "recommendations": [
            {
                "item_id": row.item_id,
                "rank": rank,
                "score": float(score),
                "retrieval_sources": row.retrieval_sources,
                "source_model_versions": row.source_model_versions,
            }
            for rank, (row, score) in enumerate(ordered, 1)
        ],
    }


@router.get("/ranking-comparisons/{version}")
async def ranking_comparison(
    version: str, session: AsyncSession = Depends(get_db_session)
) -> list[dict[str, Any]]:
    return await ranking_model_metrics(version, session)

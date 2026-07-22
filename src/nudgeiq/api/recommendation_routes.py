"""Read-only administration and development inspection for offline baselines."""

from typing import Any, cast

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from nudgeiq.database.session import get_db_session
from nudgeiq.models.recommendation import ModelVersion
from nudgeiq.recommendation.artifacts import ArtifactError, load_model
from nudgeiq.recommendation.schemas import EligibilityPolicy
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.retrieval.service import load_generator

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


# Register this static path before /models/{model_version_id}.
@router.get("/models/als/tuning-runs")
async def list_als_tuning_runs(
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    return [
        _analysis(run)
        for run in await RecommendationRepository(session).list_analysis_runs("als_tuning")
    ]


@router.get("/models/als/tuning-runs/{run_id}")
async def get_als_tuning_run(
    run_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    run = await RecommendationRepository(session).get_analysis_run(run_id)
    if run is None or run.run_type != "als_tuning":
        raise HTTPException(404, "ALS tuning run not found")
    return _analysis(run)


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


@router.get("/models/{model_version_id}/similar-items/{item_id}")
async def inspect_similar_items(
    model_version_id: str,
    item_id: str,
    limit: int = Query(10, ge=1, le=100),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    record = await _required_model(RecommendationRepository(session), model_version_id)
    if not record.artifact_path:
        raise HTTPException(409, "Model artifact is unavailable")
    try:
        model: Any
        model, manifest = load_model(record.artifact_path)
        if manifest.get("manifest_checksum") != record.artifact_checksum:
            raise ArtifactError("Artifact manifest checksum does not match model registry")
        similar = model.similar_items(item_id, limit)
    except KeyError as error:
        raise HTTPException(404, str(error)) from error
    except (ArtifactError, AttributeError) as error:
        raise HTTPException(409, str(error)) from error
    return {"model_version_id": model_version_id, "item_id": item_id, "similar_items": similar}


def _retrieval(record: Any) -> dict[str, Any]:
    return {
        "retrieval_configuration_id": record.retrieval_configuration_id,
        "name": record.name,
        "dataset_version_id": record.dataset_version_id,
        "source_model_versions": record.source_model_versions,
        "configuration": record.configuration,
        "artifact_path": record.artifact_path,
        "artifact_checksum": record.artifact_checksum,
        "status": record.status,
        "created_at": record.created_at,
    }


def _analysis(run: Any) -> dict[str, Any]:
    return {
        "run_id": run.run_id,
        "run_type": run.run_type,
        "dataset_version_id": run.dataset_version_id,
        "evaluated_split": run.evaluated_split,
        "status": run.status,
        "configuration": run.configuration,
        "summary": run.summary,
        "artifact_path": run.artifact_path,
        "artifact_checksum": run.artifact_checksum,
        "created_at": run.created_at,
    }


@router.get("/retrieval-configurations")
async def list_retrieval_configurations(
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    return [
        _retrieval(record)
        for record in await RecommendationRepository(session).list_retrieval_configurations()
    ]


@router.get("/retrieval-configurations/{retrieval_configuration_id}")
async def get_retrieval_configuration(
    retrieval_configuration_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    record = await RecommendationRepository(session).get_retrieval_configuration(
        retrieval_configuration_id
    )
    if record is None:
        raise HTTPException(404, "Retrieval configuration not found")
    return _retrieval(record)


@router.get("/retrieval-configurations/{retrieval_configuration_id}/metrics")
async def retrieval_metrics(
    retrieval_configuration_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    record = await RecommendationRepository(session).get_retrieval_configuration(
        retrieval_configuration_id
    )
    if record is None or not record.artifact_path:
        raise HTTPException(404, "Retrieval configuration not found")
    import json
    from pathlib import Path

    path = Path(record.artifact_path) / "metrics.json"
    if not path.is_file():
        raise HTTPException(404, "No retrieval evaluation report is available")
    try:
        payload = json.loads(path.read_text())
        if not isinstance(payload, dict):
            raise ValueError("retrieval metrics must be a JSON object")
        return cast(dict[str, Any], payload)
    except json.JSONDecodeError as error:
        raise HTTPException(409, "Retrieval metrics artifact is invalid") from error


@router.get("/retrieval-ablations")
async def list_retrieval_ablations(
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    return [
        _analysis(run)
        for run in await RecommendationRepository(session).list_analysis_runs("retrieval_ablation")
    ]


@router.get("/retrieval-ablations/{run_id}")
async def get_retrieval_ablation(
    run_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    run = await RecommendationRepository(session).get_analysis_run(run_id)
    if run is None or run.run_type != "retrieval_ablation":
        raise HTTPException(404, "Retrieval ablation run not found")
    return _analysis(run)


@router.get("/retrieval-ablations/{run_id}/source-contribution")
async def ablation_source_contribution(
    run_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    run = await RecommendationRepository(session).get_analysis_run(run_id)
    if run is None or run.run_type != "retrieval_ablation" or not run.summary:
        raise HTTPException(404, "Retrieval ablation run not found")
    all_sources = run.summary["results"].get("all_sources", {})
    return {
        "run_id": run_id,
        "source_contribution": all_sources.get("source_contribution", {}),
        "source_overlap": all_sources.get("source_overlap", {}),
    }


@router.get("/retrieval-ablations/{run_id}/long-tail")
async def ablation_long_tail(
    run_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    run = await RecommendationRepository(session).get_analysis_run(run_id)
    if run is None or run.run_type != "retrieval_ablation" or not run.summary:
        raise HTTPException(404, "Retrieval ablation run not found")
    return {
        "run_id": run_id,
        "long_tail": run.summary["results"].get("all_sources", {}).get("long_tail", {}),
    }


@router.get("/retrieval-configurations/{retrieval_configuration_id}/candidates/{user_id}")
async def inspect_candidates(
    retrieval_configuration_id: str,
    user_id: str,
    limit: int = Query(100, ge=1, le=200),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    try:
        record, generator = await load_generator(
            RecommendationRepository(session), retrieval_configuration_id
        )
        summary = generator.generate(user_id, limit, EligibilityPolicy())
    except ValueError as error:
        raise HTTPException(404, str(error)) from error
    except ArtifactError as error:
        raise HTTPException(409, str(error)) from error
    return {
        "retrieval_configuration_id": record.retrieval_configuration_id,
        "dataset_version_id": record.dataset_version_id,
        "user_id": user_id,
        "candidates": summary.candidates,
        "source_counts": summary.source_counts,
    }

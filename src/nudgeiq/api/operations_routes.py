"""Pipeline, promotion, shadow, and readiness administration."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from nudgeiq.database.session import get_db_session
from nudgeiq.models.operations import ShadowDeploymentStatus
from nudgeiq.monitoring.prometheus import OPTIONAL_DEPENDENCY_UP
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.pipelines.retraining import retraining_evaluation
from nudgeiq.pipelines.service import (
    approve_promotion,
    evaluate_model_promotion,
    evaluate_shadow,
    record_pipeline_run,
    reject_promotion,
    rollback_promotion,
)
from nudgeiq.recommendation.artifacts import ArtifactError
from nudgeiq.repositories.data import DataRepository
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.shadow.schemas import ShadowDeploymentConfiguration
from nudgeiq.shadow.service import (
    create_shadow_deployment,
    load_shadow_artifact,
    transition_shadow_deployment,
)

router = APIRouter(tags=["production-operations"])


class PipelineRequest(BaseModel):
    name: str
    trigger_type: str = "manual"
    configuration: dict[str, Any] = Field(default_factory=dict)


class RetrainingRequest(BaseModel):
    model_family: str = "retrieval"
    source_dataset_version: str | None = None
    incumbent_model_version: str | None = None
    configuration: dict[str, Any] = Field(default_factory=dict)


class PromotionRequest(BaseModel):
    candidate_model_version: str
    incumbent_model_version: str | None = None
    model_type: str
    candidate_metrics: dict[str, float]
    incumbent_metrics: dict[str, float] = Field(default_factory=dict)
    gates: dict[str, dict[str, Any]]
    test_split_used: bool = False
    hidden_truth_contaminated: bool = False


class ApprovalRequest(BaseModel):
    approved_by: str


class ShadowRequest(BaseModel):
    request_id: str | None = None
    active_model_version: str
    shadow_model_version: str
    active_items: list[str]
    shadow_items: list[str]
    latency_ms: float | None = None
    error: str | None = None


def _pipeline(item: Any) -> dict[str, Any]:
    return {
        "pipeline_run_id": item.pipeline_run_id,
        "pipeline_name": item.pipeline_name,
        "prefect_flow_run_id": item.prefect_flow_run_id,
        "trigger_type": item.trigger_type,
        "status": item.status,
        "configuration": item.configuration,
        "result": item.result,
        "error_message": item.error_message,
    }


def _promotion(item: Any) -> dict[str, Any]:
    return {
        "promotion_decision_id": item.promotion_decision_id,
        "candidate_model_version_id": item.candidate_model_version_id,
        "incumbent_model_version_id": item.incumbent_model_version_id,
        "model_type": item.model_type,
        "decision": item.decision,
        "reason": item.decision_reason,
        "gates": item.gates,
        "comparison_metrics": item.comparison_metrics,
        "approved_at": item.approved_at,
        "approved_by": item.approved_by,
        "artifact_path": item.artifact_path,
        "artifact_checksum": item.artifact_checksum,
    }


def _shadow(item: Any) -> dict[str, Any]:
    return {
        "shadow_run_id": item.shadow_run_id,
        "shadow_deployment_id": item.shadow_deployment_id,
        "request_id": item.recommendation_request_id,
        "active_model_version_id": item.active_model_version_id,
        "shadow_model_version_id": item.shadow_model_version_id,
        "status": item.status,
        "metrics": item.metrics,
        "latency_ms": item.latency_ms,
        "error": item.error_message,
        "artifact_path": item.artifact_path,
        "artifact_checksum": item.artifact_checksum,
        "generated_at": item.generated_at,
        "shown_to_user": item.shown_to_user,
    }


def _shadow_deployment(item: Any) -> dict[str, Any]:
    return {
        "shadow_deployment_id": item.shadow_deployment_id,
        "model_family": item.model_family,
        "active_model_version_id": item.active_model_version_id,
        "shadow_model_version_id": item.shadow_model_version_id,
        "active_retrieval_configuration_id": item.active_retrieval_configuration_id,
        "shadow_retrieval_configuration_id": item.shadow_retrieval_configuration_id,
        "traffic_percentage": item.traffic_basis_points / 100,
        "eligibility_configuration": item.eligibility_configuration,
        "status": item.status,
        "enabled": item.enabled,
        "start_at": item.start_at,
        "end_at": item.end_at,
        "configuration": item.configuration,
        "created_at": item.created_at,
        "updated_at": item.updated_at,
    }


@router.get("/pipelines/runs")
async def pipeline_runs(session: AsyncSession = Depends(get_db_session)) -> list[dict[str, Any]]:
    return [_pipeline(item) for item in await MonitoringRepository(session).list_pipeline_runs()]


@router.get("/pipelines/runs/{run_id}")
async def pipeline_run(
    run_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    item = await MonitoringRepository(session).get_pipeline_run(run_id)
    if not item:
        raise HTTPException(404, "pipeline run not found")
    return _pipeline(item)


@router.post("/pipelines/monitor")
async def create_pipeline(
    payload: PipelineRequest, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    return _pipeline(
        await record_pipeline_run(
            MonitoringRepository(session),
            name=payload.name,
            trigger=payload.trigger_type,
            configuration=payload.configuration,
        )
    )


@router.post("/pipelines/retraining-evaluation")
async def create_retraining_evaluation(
    payload: RetrainingRequest,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    configuration = payload.configuration
    if not configuration:
        configuration = json.loads(Path("configs/retraining-evaluation.json").read_text())
    try:
        return _pipeline(
            await retraining_evaluation(
                MonitoringRepository(session),
                RecommendationRepository(session),
                DataRepository(session),
                model_family=payload.model_family,
                source_dataset_version=payload.source_dataset_version,
                incumbent_model_version=payload.incumbent_model_version,
                configuration=configuration,
                artifact_root=Path("artifacts/pipelines"),
                mlflow_tracking_uri=request.app.state.settings.mlflow_tracking_uri,
            )
        )
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except RuntimeError as error:
        raise HTTPException(409, str(error)) from error


@router.get("/pipelines/retraining-evaluation/{run_id}")
async def retraining_evaluation_run(
    run_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    run = await MonitoringRepository(session).get_pipeline_run(run_id)
    if not run or run.pipeline_name != "retraining-evaluation":
        raise HTTPException(404, "retraining evaluation run not found")
    return _pipeline(run)


@router.get("/model-promotions")
async def promotions(session: AsyncSession = Depends(get_db_session)) -> list[dict[str, Any]]:
    return [_promotion(item) for item in await MonitoringRepository(session).list_promotions()]


@router.get("/model-promotions/{decision_id}")
async def promotion(
    decision_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    item = await MonitoringRepository(session).get_promotion(decision_id)
    if not item:
        raise HTTPException(404, "promotion decision not found")
    return _promotion(item)


@router.post("/model-promotions")
async def create_promotion(
    payload: PromotionRequest, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    try:
        item = await evaluate_model_promotion(
            MonitoringRepository(session),
            RecommendationRepository(session),
            candidate_version=payload.candidate_model_version,
            incumbent_version=payload.incumbent_model_version,
            model_type=payload.model_type,
            candidate_metrics=payload.candidate_metrics,
            incumbent_metrics=payload.incumbent_metrics,
            gate_configuration=payload.gates,
            artifact_root=Path("artifacts/promotion-decisions"),
            test_split_used=payload.test_split_used,
            hidden_truth_contaminated=payload.hidden_truth_contaminated,
        )
        return _promotion(item)
    except Exception as error:
        raise HTTPException(400, str(error)) from error


async def _promotion_action(
    decision_id: str, payload: ApprovalRequest, request: Request, session: AsyncSession, action: str
) -> dict[str, Any]:
    operations, models = MonitoringRepository(session), RecommendationRepository(session)
    try:
        if action == "approve":
            item = await approve_promotion(
                operations,
                models,
                decision_id,
                approved_by=payload.approved_by,
                mlflow_tracking_uri=request.app.state.settings.mlflow_tracking_uri,
            )
        elif action == "reject":
            item = await reject_promotion(operations, decision_id, approved_by=payload.approved_by)
        else:
            item = await rollback_promotion(
                operations,
                models,
                decision_id,
                approved_by=payload.approved_by,
                mlflow_tracking_uri=request.app.state.settings.mlflow_tracking_uri,
            )
        return _promotion(item)
    except LookupError as error:
        raise HTTPException(404, str(error)) from error
    except Exception as error:
        raise HTTPException(409, str(error)) from error


@router.post("/model-promotions/{decision_id}/approve")
async def approve(
    decision_id: str,
    payload: ApprovalRequest,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    return await _promotion_action(decision_id, payload, request, session, "approve")


@router.post("/model-promotions/{decision_id}/reject")
async def reject(
    decision_id: str,
    payload: ApprovalRequest,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    return await _promotion_action(decision_id, payload, request, session, "reject")


@router.post("/model-promotions/{decision_id}/rollback")
async def rollback(
    decision_id: str,
    payload: ApprovalRequest,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    return await _promotion_action(decision_id, payload, request, session, "rollback")


@router.get("/shadow-runs")
async def shadow_runs(
    request: Request, session: AsyncSession = Depends(get_db_session)
) -> list[dict[str, Any]]:
    del request
    return [_shadow(item) for item in await MonitoringRepository(session).list_shadows()]


@router.get("/shadow-runs/{run_id}")
async def shadow_run(
    run_id: str, request: Request, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    item = await MonitoringRepository(session).get_shadow(run_id)
    if not item:
        raise HTTPException(404, "shadow run not found")
    try:
        artifact = load_shadow_artifact(item, Path(request.app.state.settings.shadow_artifact_root))
    except ArtifactError as error:
        raise HTTPException(409, str(error)) from error
    return {**_shadow(item), "artifact": artifact}


@router.post("/shadow-runs")
async def create_shadow(
    payload: ShadowRequest, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    item = await evaluate_shadow(
        MonitoringRepository(session),
        request_id=payload.request_id,
        active_model_version=payload.active_model_version,
        shadow_model_version=payload.shadow_model_version,
        active_items=payload.active_items,
        shadow_items=payload.shadow_items,
        latency_ms=payload.latency_ms,
        error=payload.error,
    )
    return _shadow(item)


@router.post("/shadow-deployments")
async def post_shadow_deployment(
    payload: ShadowDeploymentConfiguration,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    try:
        item = await create_shadow_deployment(
            MonitoringRepository(session), RecommendationRepository(session), payload
        )
        return _shadow_deployment(item)
    except Exception as error:
        raise HTTPException(400, str(error)) from error


@router.get("/shadow-deployments")
async def shadow_deployments(
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    return [
        _shadow_deployment(item)
        for item in await MonitoringRepository(session).list_shadow_deployments()
    ]


@router.get("/shadow-deployments/{deployment_id}")
async def shadow_deployment(
    deployment_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    item = await MonitoringRepository(session).get_shadow_deployment(deployment_id)
    if not item:
        raise HTTPException(404, "shadow deployment not found")
    return _shadow_deployment(item)


async def _transition_shadow(
    deployment_id: str, target: ShadowDeploymentStatus, session: AsyncSession
) -> dict[str, Any]:
    try:
        return _shadow_deployment(
            await transition_shadow_deployment(MonitoringRepository(session), deployment_id, target)
        )
    except LookupError as error:
        raise HTTPException(404, str(error)) from error
    except Exception as error:
        raise HTTPException(409, str(error)) from error


@router.post("/shadow-deployments/{deployment_id}/activate")
async def activate_shadow_deployment(
    deployment_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    return await _transition_shadow(deployment_id, ShadowDeploymentStatus.ACTIVE, session)


@router.post("/shadow-deployments/{deployment_id}/pause")
async def pause_shadow_deployment(
    deployment_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    return await _transition_shadow(deployment_id, ShadowDeploymentStatus.PAUSED, session)


@router.post("/shadow-deployments/{deployment_id}/complete")
async def complete_shadow_deployment(
    deployment_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    return await _transition_shadow(deployment_id, ShadowDeploymentStatus.COMPLETED, session)


@router.get("/shadow-deployments/{deployment_id}/metrics")
async def shadow_deployment_metrics(
    deployment_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    repository = MonitoringRepository(session)
    deployment = await repository.get_shadow_deployment(deployment_id)
    if not deployment:
        raise HTTPException(404, "shadow deployment not found")
    runs = await repository.shadows_for_deployment(deployment_id)
    eligible = await repository.eligible_shadow_request_count(deployment)
    completed = [item for item in runs if item.status == "completed"]
    return {
        "shadow_deployment_id": deployment_id,
        "eligible_active_requests": eligible,
        "sampled_shadow_requests": len(runs),
        "shadow_execution_rate": len(runs) / eligible if eligible else 0.0,
        "completion_rate": len(completed) / len(runs) if runs else 0.0,
        "error_rate": sum(item.status == "failed" for item in runs) / len(runs) if runs else 0.0,
        "timeout_rate": sum(item.status == "timed_out" for item in runs) / len(runs)
        if runs
        else 0.0,
        "average_shadow_latency_ms": sum(float(item.latency_ms or 0) for item in completed)
        / len(completed)
        if completed
        else None,
        "average_top_10_overlap": sum(
            float(item.metrics.get("overlap_at_10", 0)) for item in completed
        )
        / len(completed)
        if completed
        else None,
        "stale_pending_count": sum(
            item.status == "pending"
            and (datetime.now(UTC) - item.generated_at).total_seconds() > 60
            for item in runs
        ),
        "runs": [_shadow(item) for item in runs],
    }


@router.get("/production-readiness")
async def production_readiness(
    request: Request, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    checks: dict[str, dict[str, str]] = {}
    try:
        await session.execute(text("SELECT 1"))
        checks["postgresql"] = {"status": "healthy", "required": "true"}
    except Exception:
        checks["postgresql"] = {"status": "unavailable", "required": "true"}
    try:
        await request.app.state.redis.client.ping()
        checks["redis"] = {"status": "healthy", "required": "false"}
        OPTIONAL_DEPENDENCY_UP.labels("redis").set(1)
    except Exception:
        checks["redis"] = {"status": "unavailable", "required": "false"}
        OPTIONAL_DEPENDENCY_UP.labels("redis").set(0)
    async with httpx.AsyncClient(timeout=1.0) as client:
        for name, url in (
            ("prefect", f"{request.app.state.settings.prefect_api_url.rstrip('/')}/health"),
            ("mlflow", f"{request.app.state.settings.mlflow_tracking_uri.rstrip('/')}/health"),
        ):
            try:
                response = await client.get(url)
                status_value = "healthy" if response.is_success else "unavailable"
            except httpx.HTTPError:
                status_value = "unavailable"
            checks[name] = {"status": status_value, "required": "false"}
            OPTIONAL_DEPENDENCY_UP.labels(name).set(status_value == "healthy")
    status_value = (
        "not_ready"
        if checks["postgresql"]["status"] != "healthy"
        else "degraded"
        if any(item["status"] != "healthy" for item in checks.values())
        else "healthy"
    )
    return {
        "status": status_value,
        "checks": checks,
        "required_dependencies": ["postgresql", "serving artifacts"],
        "optional_dependencies": ["redis", "prefect", "mlflow"],
        "prefect_api_url": request.app.state.settings.prefect_api_url,
        "mlflow_tracking_uri": request.app.state.settings.mlflow_tracking_uri,
        "manual_promotion_required": True,
        "test_split_reserved": True,
        "report": "docs/production-readiness.md",
    }

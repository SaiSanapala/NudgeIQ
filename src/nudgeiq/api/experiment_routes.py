"""Production recommendation/events and controlled experiment administration."""

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    status,
)
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from nudgeiq.database.session import get_db_session
from nudgeiq.experiments.replay import (
    analyze_replay,
    create_replay_run,
    execute_replay,
)
from nudgeiq.experiments.schemas import (
    ExperimentConfiguration,
    OnlineEventPayload,
    ReplayConfiguration,
)
from nudgeiq.experiments.service import (
    analyze_experiment,
    assign_user,
    create_experiment,
    ingest_event,
    resolve_active_experiment,
    serve_recommendations,
    transition_experiment,
    validate_experiment_artifacts,
)
from nudgeiq.models.experiments import ExperimentStatus, ReplayStatus
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.monitoring.snapshots import persist_serving_evidence
from nudgeiq.repositories.experiments import ExperimentRepository
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.shadow.service import execute_shadow_run, prepare_shadow_run

router = APIRouter(tags=["experiments-and-serving"])
logger = logging.getLogger(__name__)


def _experiment(record: Any) -> dict[str, Any]:
    return {
        "experiment_id": record.experiment_id,
        "name": record.name,
        "description": record.description,
        "hypothesis": record.hypothesis,
        "unit_of_randomization": record.unit_of_randomization,
        "status": record.status,
        "exclusion_group": record.exclusion_group,
        "priority": record.priority,
        "primary_metric": record.primary_metric,
        "secondary_metrics": record.secondary_metrics,
        "guardrails": record.guardrails,
        "eligibility_rules": record.eligibility_rules,
        "attribution_configuration": record.attribution_configuration,
        "source": record.source,
        "metadata": record.metadata_,
        "start_at": record.start_at,
        "end_at": record.end_at,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
    }


def _variant(record: Any) -> dict[str, Any]:
    return {
        "variant_id": record.variant_id,
        "experiment_id": record.experiment_id,
        "name": record.name,
        "description": record.description,
        "allocation_basis_points": record.allocation_basis_points,
        "is_control": record.is_control,
        "retrieval_configuration_id": record.retrieval_configuration_id,
        "ranking_model_version_id": record.ranking_model_version_id,
        "uplift_model_version_id": record.uplift_model_version_id,
        "targeting_policy_version_id": record.targeting_policy_version_id,
        "promotion_enabled": record.promotion_enabled,
        "configuration": record.configuration,
    }


def _replay(record: Any) -> dict[str, Any]:
    return {
        "replay_run_id": record.replay_run_id,
        "dataset_version_id": record.dataset_version_id,
        "experiment_id": record.experiment_id,
        "status": record.status,
        "processed_event_count": record.processed_event_count,
        "failed_event_count": record.failed_event_count,
        "request_count": record.request_count,
        "checkpoint": record.checkpoint,
        "artifact_path": record.artifact_path,
        "artifact_checksum": record.artifact_checksum,
        "error_message": record.error_message,
    }


def _http_error(error: Exception) -> HTTPException:
    if isinstance(error, (ConnectionError, OSError, SQLAlchemyError)):
        return HTTPException(503, "PostgreSQL is unavailable")
    if isinstance(error, LookupError):
        return HTTPException(404, str(error))
    if isinstance(error, PermissionError):
        return HTTPException(403, str(error))
    if isinstance(error, FileNotFoundError):
        return HTTPException(404, str(error))
    if error.__class__.__name__ == "ArtifactError":
        return HTTPException(409, str(error))
    return HTTPException(400, str(error))


@router.get("/recommendations/{user_id}")
async def production_recommendations(
    user_id: str,
    request: Request,
    background_tasks: BackgroundTasks,
    limit: int = Query(10, ge=1, le=100),
    experiment_id: str | None = Query(None),
    session_id: str | None = Query(None),
    idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    experiments = ExperimentRepository(session)
    try:
        try:
            selected = experiment_id or await resolve_active_experiment(
                experiments,
                user_id,
                environment=request.app.state.settings.environment,
            )
            result = await serve_recommendations(
                experiments,
                RecommendationRepository(session),
                experiment_id_value=selected,
                user_id=user_id,
                limit=limit,
                environment=request.app.state.settings.environment,
                context={"session_id": session_id},
                idempotency_key=idempotency_key,
            )
        except PermissionError as eligibility_error:
            active = await experiments.list_active_experiments(datetime.now(UTC))
            if not active:
                raise
            result = await serve_recommendations(
                experiments,
                RecommendationRepository(session),
                experiment_id_value=experiment_id or active[0].experiment_id,
                user_id=user_id,
                limit=limit,
                environment=request.app.state.settings.environment,
                context={"session_id": session_id},
                idempotency_key=idempotency_key,
                enroll=False,
                fallback_reason=str(eligibility_error),
            )
    except Exception as error:
        raise _http_error(error) from error
    background_tasks.add_task(
        persist_serving_evidence,
        request.app.state.settings.database_url,
        snapshots=list(result.feature_snapshots),
        candidates=list(result.candidate_evidence),
        feature_retention_days=request.app.state.settings.feature_snapshot_retention_days,
        candidate_retention_days=request.app.state.settings.candidate_evidence_retention_days,
    )
    try:
        shadow = await prepare_shadow_run(
            MonitoringRepository(session),
            request_id=result.request_id,
            user_id=user_id,
            active_retrieval_configuration_id=result.retrieval_configuration_id,
            active_ranking_model_version_id=result.ranking_model_version_id,
            active_items=[
                {
                    "item_id": item.item_id,
                    "rank": item.rank,
                    "score": item.score,
                    "retrieval_sources": item.provenance["retrieval_sources"],
                    "source_scores": item.provenance["source_scores"],
                    "source_ranks": item.provenance["source_ranks"],
                    "source_model_versions": item.provenance["source_model_versions"],
                    "fallback": item.provenance.get("fallback", False),
                }
                for item in result.recommendations
            ],
            active_latency_ms=result.latency_ms,
            at=result.generated_at,
        )
        if shadow and shadow.status == "pending":
            background_tasks.add_task(
                execute_shadow_run,
                request.app.state.settings.database_url,
                shadow.shadow_run_id,
                user_id,
                limit,
                timeout_seconds=request.app.state.settings.shadow_timeout_seconds,
                artifact_root=request.app.state.settings.shadow_artifact_root,
            )
    except Exception:
        logger.exception(
            "shadow scheduling failed without affecting active response",
            extra={"recommendation_request_id": result.request_id},
        )
    return {
        "recommendation_request_id": result.request_id,
        "user_id": result.user_id,
        "experiment_id": result.experiment_id,
        "variant_id": result.variant_id,
        "assignment_id": result.assignment_id,
        "retrieval_configuration_id": result.retrieval_configuration_id,
        "ranking_model_version_id": result.ranking_model_version_id,
        "uplift_model_version_id": result.uplift_model_version_id,
        "targeting_policy_version_id": result.targeting_policy_version_id,
        "promotion": result.promotion,
        "recommendations": [
            {
                "item_id": item.item_id,
                "rank": item.rank,
                "score": item.score,
                "score_is_probability": False,
                "provenance": item.provenance,
            }
            for item in result.recommendations
        ],
        "generated_at": result.generated_at,
        "latency_ms": result.latency_ms,
        "cache_status": result.cache_status,
        "fallback_reason": result.fallback_reason,
        "fallback": {
            "used": result.fallback_reason is not None,
            "reason": result.fallback_reason,
            "experimental_assignment_created": result.assignment_id is not None,
        },
    }


@router.post("/events", status_code=status.HTTP_201_CREATED)
async def post_event(
    payload: OnlineEventPayload,
    request: Request,
    response: Response,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    try:
        event, attribution, duplicate = await ingest_event(
            ExperimentRepository(session),
            payload,
            future_tolerance_seconds=request.app.state.settings.event_future_tolerance_seconds,
        )
    except Exception as error:
        raise _http_error(error) from error
    if duplicate:
        response.status_code = status.HTTP_200_OK
    return {
        "event_id": event.event_id,
        "status": "already_processed" if duplicate else "accepted",
        "experiment_id": event.experiment_id,
        "variant_id": event.variant_id,
        "attribution": (
            {
                "attribution_id": attribution.attribution_id,
                "rule": attribution.rule,
                "impression_id": attribution.impression_id,
                "causal": False,
            }
            if attribution
            else None
        ),
    }


@router.post("/experiments", status_code=status.HTTP_201_CREATED)
async def post_experiment(
    configuration: ExperimentConfiguration,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    try:
        record = await create_experiment(
            ExperimentRepository(session), RecommendationRepository(session), configuration
        )
    except Exception as error:
        raise _http_error(error) from error
    return _experiment(record)


@router.get("/experiments")
async def list_experiments(
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    return [_experiment(item) for item in await ExperimentRepository(session).list_experiments()]


@router.get("/experiments/{experiment_id}")
async def get_experiment(
    experiment_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    record = await ExperimentRepository(session).get_experiment(experiment_id)
    if record is None:
        raise HTTPException(404, "experiment not found")
    return _experiment(record)


async def _transition(
    experiment_id: str, target: ExperimentStatus, session: AsyncSession
) -> dict[str, Any]:
    try:
        record = await transition_experiment(
            ExperimentRepository(session), RecommendationRepository(session), experiment_id, target
        )
    except Exception as error:
        raise _http_error(error) from error
    return _experiment(record)


@router.post("/experiments/{experiment_id}/activate")
async def activate_experiment(
    experiment_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    return await _transition(experiment_id, ExperimentStatus.ACTIVE, session)


@router.post("/experiments/{experiment_id}/pause")
async def pause_experiment(
    experiment_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    return await _transition(experiment_id, ExperimentStatus.PAUSED, session)


@router.post("/experiments/{experiment_id}/complete")
async def complete_experiment(
    experiment_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    return await _transition(experiment_id, ExperimentStatus.COMPLETED, session)


@router.get("/experiments/{experiment_id}/variants")
async def experiment_variants(
    experiment_id: str, session: AsyncSession = Depends(get_db_session)
) -> list[dict[str, Any]]:
    return [_variant(item) for item in await ExperimentRepository(session).variants(experiment_id)]


@router.get("/experiments/{experiment_id}/assignments")
async def experiment_assignments(
    experiment_id: str, session: AsyncSession = Depends(get_db_session)
) -> list[dict[str, Any]]:
    return [
        {
            "assignment_id": item.assignment_id,
            "user_id": item.user_id,
            "variant_id": item.variant_id,
            "bucket": item.bucket,
            "assigned_at": item.assigned_at,
        }
        for item in await ExperimentRepository(session).list_assignments(experiment_id)
    ]


@router.get("/experiments/{experiment_id}/users/{user_id}")
async def experiment_user(
    experiment_id: str, user_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    assignment = await ExperimentRepository(session).get_assignment(experiment_id, user_id)
    if assignment is None:
        raise HTTPException(404, "assignment not found")
    return {
        "assignment_id": assignment.assignment_id,
        "experiment_id": experiment_id,
        "user_id": user_id,
        "variant_id": assignment.variant_id,
        "bucket": assignment.bucket,
        "eligibility_snapshot": assignment.eligibility_snapshot,
    }


@router.get("/experiments/{experiment_id}/validate")
async def validate_experiment(
    experiment_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    try:
        return await validate_experiment_artifacts(
            ExperimentRepository(session), RecommendationRepository(session), experiment_id
        )
    except Exception as error:
        raise _http_error(error) from error


@router.post("/experiments/{experiment_id}/assign/{user_id}")
async def assign_experiment_user(
    experiment_id: str,
    user_id: str,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    try:
        assignment = await assign_user(
            ExperimentRepository(session),
            experiment_id,
            user_id,
            environment=request.app.state.settings.environment,
        )
    except Exception as error:
        raise _http_error(error) from error
    return {
        "assignment_id": assignment.assignment_id,
        "variant_id": assignment.variant_id,
        "bucket": assignment.bucket,
    }


@router.post("/experiments/{experiment_id}/analyze")
async def post_experiment_analysis(
    experiment_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    try:
        analysis = await analyze_experiment(
            ExperimentRepository(session),
            experiment_id,
            artifact_root=Path("artifacts/experiments"),
        )
    except Exception as error:
        raise _http_error(error) from error
    return analysis.summary


@router.get("/experiments/{experiment_id}/results")
async def experiment_results(
    experiment_id: str, session: AsyncSession = Depends(get_db_session)
) -> list[dict[str, Any]]:
    return [item.summary for item in await ExperimentRepository(session).analyses(experiment_id)]


@router.get("/experiments/{experiment_id}/guardrails")
async def experiment_guardrails(
    experiment_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    results = await experiment_results(experiment_id, session)
    return results[0].get("guardrails", {}) if results else {}


@router.get("/experiments/{experiment_id}/srm")
async def experiment_srm(
    experiment_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    results = await experiment_results(experiment_id, session)
    return results[0].get("sample_ratio_mismatch", {}) if results else {}


class ReplayRequest(BaseModel):
    dataset_version_id: str
    experiment_id: str
    configuration: ReplayConfiguration = ReplayConfiguration()


@router.post("/replay-runs", status_code=status.HTTP_201_CREATED)
async def post_replay(
    payload: ReplayRequest,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    repository = ExperimentRepository(session)
    try:
        run = await create_replay_run(
            repository,
            dataset_version_id=payload.dataset_version_id,
            experiment_id=payload.experiment_id,
            configuration=payload.configuration,
            artifact_root=Path("artifacts/replay"),
        )
        run = await execute_replay(
            repository,
            RecommendationRepository(session),
            run,
            environment=request.app.state.settings.environment,
        )
    except Exception as error:
        raise _http_error(error) from error
    return _replay(run)


@router.get("/replay-runs")
async def list_replay_runs(
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    return [_replay(item) for item in await ExperimentRepository(session).list_replays()]


@router.get("/replay-runs/{replay_run_id}")
async def get_replay_run(
    replay_run_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    run = await ExperimentRepository(session).get_replay(replay_run_id)
    if run is None:
        raise HTTPException(404, "replay run not found")
    return _replay(run)


@router.post("/replay-runs/{replay_run_id}/resume")
async def resume_replay_run(
    replay_run_id: str,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    repository = ExperimentRepository(session)
    run = await repository.get_replay(replay_run_id)
    if run is None:
        raise HTTPException(404, "replay run not found")
    try:
        run = await execute_replay(
            repository,
            RecommendationRepository(session),
            run,
            environment=request.app.state.settings.environment,
        )
    except Exception as error:
        raise _http_error(error) from error
    return _replay(run)


@router.post("/replay-runs/{replay_run_id}/cancel")
async def cancel_replay_run(
    replay_run_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    repository = ExperimentRepository(session)
    run = await repository.get_replay(replay_run_id)
    if run is None:
        raise HTTPException(404, "replay run not found")
    if run.status not in {ReplayStatus.PENDING, ReplayStatus.RUNNING, ReplayStatus.FAILED}:
        raise HTTPException(409, "replay status cannot be cancelled")
    run.status = ReplayStatus.CANCELLED
    run.completed_at = datetime.now(UTC)
    await repository.commit()
    return _replay(run)


@router.post("/replay-runs/{replay_run_id}/analyze")
async def post_replay_analysis(
    replay_run_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    repository = ExperimentRepository(session)
    run = await repository.get_replay(replay_run_id)
    if run is None:
        raise HTTPException(404, "replay run not found")
    analysis = await analyze_replay(repository, run, Path("artifacts/experiments"))
    return cast(dict[str, Any], analysis.summary)


@router.get("/replay-runs/{replay_run_id}/results")
async def replay_results(
    replay_run_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    run = await ExperimentRepository(session).get_replay(replay_run_id)
    if run is None:
        raise HTTPException(404, "replay run not found")
    return {**_replay(run), "semantics": "observational replay; not causal evidence"}

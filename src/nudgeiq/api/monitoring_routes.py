"""Thin monitoring and alert administration routes."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from nudgeiq.database.session import get_db_session
from nudgeiq.models.operations import AlertStatus
from nudgeiq.monitoring.reference_profiles import (
    approve_reference_profile,
    archive_reference_profile,
    build_reference_profile,
    load_reference_profile,
    reject_reference_profile,
)
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.monitoring.schemas import MonitoringWindow
from nudgeiq.monitoring.service import load_monitoring_configuration, run_monitoring
from nudgeiq.recommendation.artifacts import ArtifactError
from nudgeiq.repositories.recommendation import RecommendationRepository

router = APIRouter(tags=["monitoring"])


class MonitoringRequest(BaseModel):
    monitoring_type: str
    window: str = "24h"
    dataset_version_id: str | None = None
    model_version_id: str | None = None
    policy_version_id: str | None = None
    experiment_id: str | None = None
    replay_run_id: str | None = None


class ReferenceProfileRequest(BaseModel):
    model_version_id: str
    source_split: str = "train"


class ReferenceApprovalRequest(BaseModel):
    approved_by: str


class ReferenceRejectionRequest(BaseModel):
    rejected_by: str
    reason: str


class AlertSuppressionRequest(BaseModel):
    suppressed_by: str
    reason: str
    expires_in_seconds: int | None = None


def _run_payload(item: Any) -> dict[str, Any]:
    return {
        "monitoring_run_id": item.monitoring_run_id,
        "monitoring_type": item.monitoring_type,
        "status": item.status,
        "window": {"start": item.current_window_start, "end": item.current_window_end},
        "summary": item.summary,
        "artifact_path": item.artifact_path,
        "artifact_checksum": item.artifact_checksum,
        "error_message": item.error_message,
    }


def _alert_payload(item: Any) -> dict[str, Any]:
    return {
        "alert_id": item.alert_id,
        "monitoring_run_id": item.monitoring_run_id,
        "type": item.alert_type,
        "severity": item.severity,
        "status": item.status,
        "title": item.title,
        "metric_name": item.metric_name,
        "observed_value": item.observed_value,
        "threshold": item.threshold,
        "first_detected_at": item.first_detected_at,
        "last_detected_at": item.last_detected_at,
        "metadata": item.metadata_,
        "suppressed_at": item.suppressed_at,
        "suppressed_by": item.suppressed_by,
        "suppression_reason": item.suppression_reason,
        "suppression_expires_at": item.suppression_expires_at,
    }


def _reference_payload(item: Any) -> dict[str, Any]:
    return {
        "reference_profile_id": item.reference_profile_id,
        "model_version_id": item.model_version_id,
        "feature_set_version": item.feature_set_version,
        "dataset_version_id": item.dataset_version_id,
        "source_split": item.source_split,
        "reference_window": [item.reference_window_start, item.reference_window_end],
        "sample_size": item.sample_size,
        "comparison": item.comparison,
        "artifact_path": item.artifact_path,
        "artifact_checksum": item.artifact_checksum,
        "status": item.status,
        "approved_by": item.approved_by,
        "approved_at": item.approved_at,
        "rejected_by": item.rejected_by,
        "rejected_at": item.rejected_at,
        "rejection_reason": item.rejection_reason,
    }


async def _execute(
    request: Request, session: AsyncSession, payload: MonitoringRequest
) -> dict[str, Any]:
    settings = request.app.state.settings
    try:
        specialized = Path(f"configs/monitoring-{payload.monitoring_type.replace('_', '-')}.json")
        run = await run_monitoring(
            MonitoringRepository(session),
            monitoring_type=payload.monitoring_type,
            window=MonitoringWindow.trailing(payload.window),
            configuration=load_monitoring_configuration(
                specialized if specialized.is_file() else Path(settings.monitoring_config_path)
            ),
            artifact_root=Path(settings.monitoring_artifact_root),
            subject={
                "dataset_version_id": payload.dataset_version_id,
                "model_version_id": payload.model_version_id,
                "policy_version_id": payload.policy_version_id,
                "experiment_id": payload.experiment_id,
                "replay_run_id": payload.replay_run_id,
            },
        )
        return _run_payload(run)
    except Exception as error:
        raise HTTPException(400, str(error)) from error


@router.get("/monitoring/runs")
async def monitoring_runs(session: AsyncSession = Depends(get_db_session)) -> list[dict[str, Any]]:
    return [_run_payload(item) for item in await MonitoringRepository(session).list_runs()]


@router.get("/monitoring/runs/{monitoring_run_id}")
async def monitoring_run(
    monitoring_run_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    repository = MonitoringRepository(session)
    item = await repository.get_run(monitoring_run_id)
    if not item:
        raise HTTPException(404, "monitoring run not found")
    payload = _run_payload(item)
    payload["metrics"] = [
        {
            "name": metric.metric_name,
            "value": metric.metric_value,
            "status": metric.status,
            "severity": metric.severity,
            "sample_size": metric.sample_size,
            "segment": metric.segment,
        }
        for metric in await repository.metrics_for_run(monitoring_run_id)
    ]
    return payload


@router.post("/monitoring/run")
async def post_monitoring(
    payload: MonitoringRequest, request: Request, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    return await _execute(request, session, payload)


@router.post("/monitoring/reference-profiles")
async def post_reference_profile(
    payload: ReferenceProfileRequest,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    try:
        item = await build_reference_profile(
            MonitoringRepository(session),
            RecommendationRepository(session),
            model_version_id=payload.model_version_id,
            source_split=payload.source_split,
            artifact_root=Path(request.app.state.settings.monitoring_artifact_root)
            / "drift-reference",
        )
        return _reference_payload(item)
    except (ValueError, ArtifactError) as error:
        raise HTTPException(409, str(error)) from error


@router.get("/monitoring/reference-profiles")
async def reference_profiles(
    model_version_id: str | None = None,
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    return [
        _reference_payload(item)
        for item in await MonitoringRepository(session).list_reference_profiles(model_version_id)
    ]


@router.get("/monitoring/reference-profiles/{reference_profile_id}")
async def reference_profile(
    reference_profile_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    item = await MonitoringRepository(session).get_reference_profile(reference_profile_id)
    if not item:
        raise HTTPException(404, "reference profile not found")
    try:
        load_reference_profile(item)
    except ArtifactError as error:
        raise HTTPException(409, str(error)) from error
    return _reference_payload(item)


@router.post("/monitoring/reference-profiles/{reference_profile_id}/approve")
async def approve_reference(
    reference_profile_id: str,
    payload: ReferenceApprovalRequest,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    try:
        return _reference_payload(
            await approve_reference_profile(
                MonitoringRepository(session), reference_profile_id, approved_by=payload.approved_by
            )
        )
    except LookupError as error:
        raise HTTPException(404, str(error)) from error
    except (ValueError, ArtifactError) as error:
        raise HTTPException(409, str(error)) from error


@router.post("/monitoring/reference-profiles/{reference_profile_id}/archive")
async def archive_reference(
    reference_profile_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    try:
        return _reference_payload(
            await archive_reference_profile(MonitoringRepository(session), reference_profile_id)
        )
    except LookupError as error:
        raise HTTPException(404, str(error)) from error
    except ValueError as error:
        raise HTTPException(409, str(error)) from error


@router.post("/monitoring/reference-profiles/{reference_profile_id}/reject")
async def reject_reference(
    reference_profile_id: str,
    payload: ReferenceRejectionRequest,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    try:
        return _reference_payload(
            await reject_reference_profile(
                MonitoringRepository(session),
                reference_profile_id,
                rejected_by=payload.rejected_by,
                reason=payload.reason,
            )
        )
    except LookupError as error:
        raise HTTPException(404, str(error)) from error
    except ValueError as error:
        raise HTTPException(409, str(error)) from error


@router.post("/monitoring/{monitoring_type}")
async def post_specialized_monitoring(
    monitoring_type: str,
    payload: MonitoringRequest,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    allowed = {
        "delayed-quality": "delayed_quality",
        "retrieval-sources": "retrieval_sources",
        "popularity-bands": "popularity_bands",
        "experiment-integrity": "experiment_integrity",
        "policy": "policy",
        "replay-integrity": "replay_integrity",
    }
    if monitoring_type not in allowed:
        raise HTTPException(404, "unknown monitoring type")
    return await _execute(
        request, session, payload.model_copy(update={"monitoring_type": allowed[monitoring_type]})
    )


@router.get("/monitoring/{monitoring_type}")
async def get_monitoring(
    monitoring_type: str,
    request: Request,
    window: str = Query("24h"),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    if monitoring_type not in {"system", "data-quality", "recommendations"}:
        raise HTTPException(404, "unknown monitoring type")
    return await _execute(
        request,
        session,
        MonitoringRequest(monitoring_type=monitoring_type.replace("-", "_"), window=window),
    )


@router.get("/monitoring/models/{model_version}/drift")
async def model_drift(
    model_version: str,
    request: Request,
    window: str = Query("7d"),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    return await _execute(
        request,
        session,
        MonitoringRequest(
            monitoring_type="feature_drift", window=window, model_version_id=model_version
        ),
    )


@router.get("/monitoring/policies/{policy_version}")
async def policy_monitoring(
    policy_version: str,
    request: Request,
    window: str = Query("7d"),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    return await _execute(
        request,
        session,
        MonitoringRequest(
            monitoring_type="uplift", window=window, policy_version_id=policy_version
        ),
    )


@router.get("/monitoring/experiments/{experiment_id}")
async def experiment_monitoring(
    experiment_id: str,
    request: Request,
    window: str = Query("7d"),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    return await _execute(
        request,
        session,
        MonitoringRequest(monitoring_type="experiment", window=window, experiment_id=experiment_id),
    )


@router.get("/monitoring/replays/{replay_run_id}")
async def replay_monitoring(
    replay_run_id: str,
    request: Request,
    window: str = Query("7d"),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    return await _execute(
        request,
        session,
        MonitoringRequest(monitoring_type="replay", window=window, replay_run_id=replay_run_id),
    )


@router.get("/alerts")
async def alerts(session: AsyncSession = Depends(get_db_session)) -> list[dict[str, Any]]:
    return [_alert_payload(item) for item in await MonitoringRepository(session).list_alerts()]


@router.get("/alerts/{alert_id}")
async def alert(alert_id: str, session: AsyncSession = Depends(get_db_session)) -> dict[str, Any]:
    item = await MonitoringRepository(session).get_alert(alert_id)
    if not item:
        raise HTTPException(404, "alert not found")
    return _alert_payload(item)


async def _transition_alert(
    alert_id: str, target: AlertStatus, session: AsyncSession
) -> dict[str, Any]:
    repository = MonitoringRepository(session)
    item = await repository.get_alert(alert_id)
    if not item:
        raise HTTPException(404, "alert not found")
    now = datetime.now(UTC)
    if target is AlertStatus.ACKNOWLEDGED and item.status == AlertStatus.OPEN.value:
        item.status, item.acknowledged_at = target.value, now
    elif target is AlertStatus.RESOLVED and item.status in {
        AlertStatus.OPEN.value,
        AlertStatus.ACKNOWLEDGED.value,
    }:
        item.status, item.resolved_at = target.value, now
    else:
        raise HTTPException(409, "invalid alert transition")
    await repository.commit()
    return _alert_payload(item)


@router.post("/alerts/{alert_id}/acknowledge")
async def acknowledge_alert(
    alert_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    return await _transition_alert(alert_id, AlertStatus.ACKNOWLEDGED, session)


@router.post("/alerts/{alert_id}/resolve")
async def resolve_alert(
    alert_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    return await _transition_alert(alert_id, AlertStatus.RESOLVED, session)


@router.post("/alerts/{alert_id}/suppress")
async def suppress_alert(
    alert_id: str,
    payload: AlertSuppressionRequest,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    repository = MonitoringRepository(session)
    item = await repository.get_alert(alert_id)
    if not item:
        raise HTTPException(404, "alert not found")
    if item.status not in {AlertStatus.OPEN.value, AlertStatus.ACKNOWLEDGED.value}:
        raise HTTPException(409, "only open or acknowledged alerts can be suppressed")
    if not payload.reason.strip():
        raise HTTPException(422, "suppression reason is required")
    now = datetime.now(UTC)
    item.metadata_ = {**item.metadata_, "pre_suppression_status": item.status}
    item.status = AlertStatus.SUPPRESSED.value
    item.suppressed_at = now
    item.suppressed_by = payload.suppressed_by
    item.suppression_reason = payload.reason.strip()
    item.suppression_expires_at = (
        now + timedelta(seconds=payload.expires_in_seconds) if payload.expires_in_seconds else None
    )
    await repository.commit()
    return _alert_payload(item)


@router.post("/alerts/{alert_id}/unsuppress")
async def unsuppress_alert(
    alert_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    repository = MonitoringRepository(session)
    item = await repository.get_alert(alert_id)
    if not item:
        raise HTTPException(404, "alert not found")
    if item.status != AlertStatus.SUPPRESSED.value:
        raise HTTPException(409, "only suppressed alerts can be unsuppressed")
    item.status = str(item.metadata_.get("pre_suppression_status", AlertStatus.OPEN.value))
    item.metadata_ = {**item.metadata_, "unsuppressed_at": datetime.now(UTC).isoformat()}
    await repository.commit()
    return _alert_payload(item)

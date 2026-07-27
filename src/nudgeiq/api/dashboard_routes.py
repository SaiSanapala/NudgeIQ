"""Bounded read models for the local portfolio dashboard."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from redis.exceptions import RedisError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from nudgeiq.database.session import get_db_session
from nudgeiq.models.data import Item, User
from nudgeiq.models.experiments import (
    Experiment,
    ExperimentStatus,
    PromotionDecision,
    RecommendationImpression,
    RecommendationRequest,
    ReplayRun,
)
from nudgeiq.models.operations import Alert, MonitoringRun, PipelineRun
from nudgeiq.models.recommendation import ModelVersion, RetrievalConfiguration, TrainingStatus
from nudgeiq.models.uplift import TargetingPolicyVersion

router = APIRouter(prefix="/dashboard", tags=["dashboard"])

DEMO_USER_LABELS = {
    "1": ("Warm runner", "warm"),
    "2": ("Low-history listener", "low_history"),
    "3": ("Price-sensitive home cook", "price_sensitive"),
    "4": ("Cart-abandonment traveler", "cart_abandonment"),
    "5": ("Promotion-insensitive tracker", "promotion_insensitive"),
    "10": ("Cold-start explorer", "cold"),
}

DEMO_ITEM_LABELS = {
    "1": "Running Shoes",
    "2": "Wireless Headphones",
    "3": "Coffee Maker",
    "4": "Travel Backpack",
    "5": "Fitness Tracker",
    "6": "Insulated Bottle",
    "7": "Desk Lamp",
    "8": "Yoga Mat",
    "9": "Mechanical Keyboard",
    "10": "Portable Charger",
}


def _page(page: int, page_size: int) -> tuple[int, int]:
    """Return a safe offset and bound shared by dashboard list endpoints."""
    return (page - 1) * page_size, page_size


async def _optional_health(url: str) -> dict[str, str]:
    try:
        async with httpx.AsyncClient(timeout=1.0) as client:
            response = await client.get(url)
        return {"status": "healthy" if response.is_success else "degraded"}
    except (httpx.HTTPError, OSError):
        return {"status": "unavailable"}


@router.get("/overview")
async def overview(
    request: Request, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    """Aggregate bounded operational metadata without duplicating business logic."""
    settings = request.app.state.settings
    latest_model = await session.scalar(
        select(ModelVersion)
        .where(ModelVersion.training_status == TrainingStatus.COMPLETED)
        .order_by(ModelVersion.created_at.desc())
        .limit(1)
    )
    latest_retrieval = await session.scalar(
        select(RetrievalConfiguration)
        .where(RetrievalConfiguration.status == TrainingStatus.COMPLETED)
        .order_by(RetrievalConfiguration.created_at.desc())
        .limit(1)
    )
    latest_policy = await session.scalar(
        select(TargetingPolicyVersion)
        .where(TargetingPolicyVersion.status == TrainingStatus.COMPLETED)
        .order_by(TargetingPolicyVersion.created_at.desc())
        .limit(1)
    )
    latest_monitoring = await session.scalar(
        select(MonitoringRun).order_by(MonitoringRun.created_at.desc()).limit(1)
    )
    latest_replay = await session.scalar(
        select(ReplayRun).order_by(ReplayRun.created_at.desc()).limit(1)
    )
    latest_pipeline = await session.scalar(
        select(PipelineRun).order_by(PipelineRun.created_at.desc()).limit(1)
    )
    redis_status = "healthy"
    try:
        await request.app.state.redis.client.ping()
    except RedisError:
        redis_status = "unavailable"
    active_experiments = int(
        await session.scalar(
            select(func.count())
            .select_from(Experiment)
            .where(Experiment.status == ExperimentStatus.ACTIVE)
        )
        or 0
    )
    open_alerts = int(
        await session.scalar(
            select(func.count())
            .select_from(Alert)
            .where(Alert.status.in_(("open", "acknowledged", "suppressed")))
        )
        or 0
    )
    return {
        "project": "NudgeIQ",
        "purpose": (
            "Two-stage recommendations, causal-promotion simulation, experiments, and MLOps."
        ),
        "version_endpoint": "/version",
        "environment": settings.environment,
        "demo_mode": settings.demo_mode,
        "evidence_type": "local_demo" if settings.demo_mode else "live_local",
        "certification": "not_production_certified",
        "generated_at": datetime.now(UTC),
        "services": {
            "api": {"status": "healthy"},
            "postgres": {"status": "healthy"},
            "redis": {"status": redis_status},
            "prefect": await _optional_health(
                settings.prefect_api_url.removesuffix("/api") + "/api/health"
            ),
            "mlflow": await _optional_health(settings.mlflow_tracking_uri + "/health"),
        },
        "active_retrieval_configuration": (
            latest_retrieval.retrieval_configuration_id if latest_retrieval else None
        ),
        "latest_model": latest_model.model_version_id if latest_model else None,
        "latest_model_family": latest_model.model_type if latest_model else None,
        "latest_targeting_policy": (
            latest_policy.targeting_policy_version_id if latest_policy else None
        ),
        "active_experiment_count": active_experiments,
        "open_alert_count": open_alerts,
        "recent_monitoring": (
            {
                "id": latest_monitoring.monitoring_run_id,
                "type": latest_monitoring.monitoring_type,
                "status": latest_monitoring.status,
            }
            if latest_monitoring
            else None
        ),
        "recent_replay": (
            {"id": latest_replay.replay_run_id, "status": latest_replay.status}
            if latest_replay
            else None
        ),
        "recent_pipeline": (
            {"id": latest_pipeline.pipeline_run_id, "status": latest_pipeline.status}
            if latest_pipeline
            else None
        ),
    }


@router.get("/users")
async def demo_users(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    offset, limit = _page(page, page_size)
    total = int(await session.scalar(select(func.count()).select_from(User)) or 0)
    rows = list(
        (
            await session.scalars(select(User).order_by(User.user_id).offset(offset).limit(limit))
        ).all()
    )
    return {
        "items": [
            {
                "user_id": row.user_id,
                "label": DEMO_USER_LABELS.get(row.user_id, (f"User {row.user_id}", "standard"))[0],
                "segment": DEMO_USER_LABELS.get(row.user_id, (f"User {row.user_id}", "standard"))[
                    1
                ],
                "total_interactions": row.total_interactions,
                "first_seen_at": row.first_seen_at,
                "last_seen_at": row.last_seen_at,
                "evidence_type": "synthetic_fixture"
                if row.user_id in DEMO_USER_LABELS
                else "persisted",
            }
            for row in rows
        ],
        "page": page,
        "page_size": page_size,
        "total": total,
    }


@router.get("/items")
async def demo_items(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=100),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    offset, limit = _page(page, page_size)
    total = int(await session.scalar(select(func.count()).select_from(Item)) or 0)
    rows = list(
        (
            await session.scalars(select(Item).order_by(Item.item_id).offset(offset).limit(limit))
        ).all()
    )
    return {
        "items": [
            {
                "item_id": row.item_id,
                "label": row.name
                or DEMO_ITEM_LABELS.get(row.item_id, f"Catalog item {row.item_id}"),
                "category_id": row.category_id,
                "brand": row.brand,
                "price": float(row.price) if row.price is not None else None,
                "active": row.active,
                "evidence_type": "presentation_alias" if not row.name else "persisted",
            }
            for row in rows
        ],
        "page": page,
        "page_size": page_size,
        "total": total,
    }


@router.get("/catalog")
async def demo_catalog(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=100),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    """Expose the same bounded catalog read model under a dashboard-oriented name."""
    return await demo_items(page, page_size, session)


@router.get("/recommendations/{request_id}")
async def recommendation_detail(
    request_id: str,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    """Return one request with bounded impressions and promotion provenance."""
    record = await session.get(RecommendationRequest, request_id)
    if record is None:
        raise HTTPException(404, "recommendation request not found")
    impressions = list(
        (
            await session.scalars(
                select(RecommendationImpression)
                .where(RecommendationImpression.recommendation_request_id == request_id)
                .order_by(RecommendationImpression.rank)
                .limit(100)
            )
        ).all()
    )
    promotion = await session.scalar(
        select(PromotionDecision)
        .where(PromotionDecision.recommendation_request_id == request_id)
        .limit(1)
    )
    return {
        "request": {
            "recommendation_request_id": record.recommendation_request_id,
            "user_id": record.user_id,
            "experiment_id": record.experiment_id,
            "variant_id": record.variant_id,
            "retrieval_configuration_id": record.retrieval_configuration_id,
            "ranking_model_version_id": record.ranking_model_version_id,
            "uplift_model_version_id": record.uplift_model_version_id,
            "targeting_policy_version_id": record.targeting_policy_version_id,
            "candidate_count": record.candidate_count,
            "returned_count": record.returned_count,
            "fallback_reason": record.fallback_reason,
            "cache_status": record.cache_status,
            "latency_ms": record.latency_ms,
            "status": record.status,
            "created_at": record.created_at,
        },
        "impressions": [
            {
                "impression_id": item.impression_id,
                "item_id": item.item_id,
                "rank": item.rank,
                "score": item.score,
                "score_is_probability": False,
                "retrieval_sources": item.retrieval_sources,
                "source_scores": item.source_scores,
                "source_ranks": item.source_ranks,
                "provenance": item.provenance,
            }
            for item in impressions
        ],
        "promotion": (
            {
                "promotion_decision_id": promotion.promotion_decision_id,
                "offered": promotion.offered,
                "reason": promotion.reason,
                "uplift_model_version_id": promotion.uplift_model_version_id,
                "targeting_policy_version_id": promotion.targeting_policy_version_id,
                "estimated_uplift": promotion.estimated_uplift,
                "expected_incremental_revenue": promotion.expected_incremental_revenue,
                "expected_cost": promotion.expected_cost,
                "expected_incremental_profit": promotion.expected_incremental_profit,
            }
            if promotion
            else None
        ),
        "evidence_type": "live_local",
    }

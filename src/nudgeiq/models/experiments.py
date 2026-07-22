"""Persistent experiment, online serving, attribution, and replay entities."""

from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from nudgeiq.database.base import Base
from nudgeiq.models.recommendation import _enum_values


class ExperimentStatus(StrEnum):
    DRAFT = "draft"
    SCHEDULED = "scheduled"
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class ReplayStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    COMPLETED_WITH_ERRORS = "completed_with_errors"


class Experiment(Base):
    __tablename__ = "experiments"

    experiment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    hypothesis: Mapped[str] = mapped_column(Text, nullable=False, default="")
    unit_of_randomization: Mapped[str] = mapped_column(String(32), nullable=False, default="user")
    assignment_salt: Mapped[str] = mapped_column(String(255), nullable=False)
    exclusion_group: Mapped[str | None] = mapped_column(String(128), index=True)
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    primary_metric: Mapped[str] = mapped_column(String(128), nullable=False)
    secondary_metrics: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    guardrails: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    eligibility_rules: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    attribution_configuration: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict
    )
    configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    source: Mapped[str] = mapped_column(String(128), nullable=False, default="api")
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict
    )
    status: Mapped[ExperimentStatus] = mapped_column(
        Enum(ExperimentStatus, name="experiment_status", values_callable=_enum_values),
        nullable=False,
    )
    start_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    end_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class ExperimentVariant(Base):
    __tablename__ = "experiment_variants"
    __table_args__ = (
        UniqueConstraint("experiment_id", "name", name="uq_experiment_variant_name"),
        CheckConstraint(
            "allocation_basis_points >= 0 AND allocation_basis_points <= 10000",
            name="ck_variant_allocation_basis_points",
        ),
    )

    variant_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.experiment_id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    allocation_basis_points: Mapped[int] = mapped_column(Integer, nullable=False)
    is_control: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    retrieval_configuration_id: Mapped[str | None] = mapped_column(
        ForeignKey("retrieval_configurations.retrieval_configuration_id")
    )
    ranking_model_version_id: Mapped[str | None] = mapped_column(
        ForeignKey("model_versions.model_version_id")
    )
    uplift_model_version_id: Mapped[str | None] = mapped_column(
        ForeignKey("model_versions.model_version_id")
    )
    targeting_policy_version_id: Mapped[str | None] = mapped_column(
        ForeignKey("targeting_policy_versions.targeting_policy_version_id")
    )
    promotion_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class ExperimentAssignment(Base):
    __tablename__ = "experiment_assignments"
    __table_args__ = (
        UniqueConstraint("experiment_id", "user_id", name="uq_experiment_assignment_user"),
        CheckConstraint("bucket >= 0 AND bucket < 10000", name="ck_assignment_bucket"),
    )

    assignment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.experiment_id", ondelete="CASCADE"), nullable=False, index=True
    )
    variant_id: Mapped[str] = mapped_column(
        ForeignKey("experiment_variants.variant_id"), nullable=False, index=True
    )
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"), nullable=False, index=True)
    bucket: Mapped[int] = mapped_column(Integer, nullable=False)
    eligibility_snapshot: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    assignment_version: Mapped[str] = mapped_column(String(64), nullable=False)
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict
    )
    assigned_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class RecommendationRequest(Base):
    __tablename__ = "recommendation_requests"
    __table_args__ = (
        UniqueConstraint("idempotency_key", name="uq_recommendation_request_idempotency"),
        CheckConstraint("requested_limit > 0", name="ck_recommendation_request_limit"),
        CheckConstraint(
            "candidate_count >= 0 AND returned_count >= 0 AND returned_count <= candidate_count",
            name="ck_recommendation_request_counts",
        ),
    )

    recommendation_request_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(255))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"), nullable=False, index=True)
    experiment_id: Mapped[str | None] = mapped_column(ForeignKey("experiments.experiment_id"))
    variant_id: Mapped[str | None] = mapped_column(ForeignKey("experiment_variants.variant_id"))
    assignment_id: Mapped[str | None] = mapped_column(
        ForeignKey("experiment_assignments.assignment_id")
    )
    retrieval_configuration_id: Mapped[str | None] = mapped_column(String(64))
    ranking_model_version_id: Mapped[str | None] = mapped_column(String(64))
    uplift_model_version_id: Mapped[str | None] = mapped_column(String(64))
    targeting_policy_version_id: Mapped[str | None] = mapped_column(String(64))
    session_id: Mapped[str | None] = mapped_column(String(255))
    requested_limit: Mapped[int] = mapped_column(Integer, nullable=False)
    candidate_count: Mapped[int] = mapped_column(Integer, nullable=False)
    returned_count: Mapped[int] = mapped_column(Integer, nullable=False)
    context: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    fallback_reason: Mapped[str | None] = mapped_column(String(255))
    cache_status: Mapped[str] = mapped_column(String(32), nullable=False, default="miss")
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    error_code: Mapped[str | None] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )


class RecommendationImpression(Base):
    __tablename__ = "recommendation_impressions"
    __table_args__ = (
        UniqueConstraint("recommendation_request_id", "item_id", name="uq_request_impression_item"),
        CheckConstraint("rank > 0", name="ck_impression_rank"),
    )

    impression_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    recommendation_request_id: Mapped[str] = mapped_column(
        ForeignKey("recommendation_requests.recommendation_request_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"), nullable=False, index=True)
    item_id: Mapped[str] = mapped_column(ForeignKey("items.item_id"), nullable=False, index=True)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    experiment_id: Mapped[str | None] = mapped_column(ForeignKey("experiments.experiment_id"))
    variant_id: Mapped[str | None] = mapped_column(ForeignKey("experiment_variants.variant_id"))
    model_version_id: Mapped[str | None] = mapped_column(String(64))
    retrieval_sources: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    source_scores: Mapped[dict[str, float]] = mapped_column(JSONB, nullable=False, default=dict)
    source_ranks: Mapped[dict[str, int]] = mapped_column(JSONB, nullable=False, default=dict)
    provenance: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict
    )
    displayed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )


class PromotionDecision(Base):
    __tablename__ = "promotion_decisions"
    __table_args__ = (
        UniqueConstraint("recommendation_request_id", name="uq_promotion_decision_request"),
    )

    promotion_decision_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    recommendation_request_id: Mapped[str] = mapped_column(
        ForeignKey("recommendation_requests.recommendation_request_id", ondelete="CASCADE"),
        nullable=False,
    )
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"), nullable=False, index=True)
    experiment_id: Mapped[str | None] = mapped_column(ForeignKey("experiments.experiment_id"))
    variant_id: Mapped[str | None] = mapped_column(ForeignKey("experiment_variants.variant_id"))
    promotion_id: Mapped[str | None] = mapped_column(String(128))
    offered: Mapped[bool] = mapped_column(Boolean, nullable=False)
    reason: Mapped[str] = mapped_column(String(255), nullable=False)
    uplift_model_version_id: Mapped[str | None] = mapped_column(String(64))
    targeting_policy_version_id: Mapped[str | None] = mapped_column(String(64))
    estimated_uplift: Mapped[float | None] = mapped_column(Float)
    expected_incremental_revenue: Mapped[float | None] = mapped_column(Float)
    expected_cost: Mapped[float | None] = mapped_column(Float)
    expected_incremental_profit: Mapped[float | None] = mapped_column(Float)
    configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict
    )
    decided_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )


class OnlineEvent(Base):
    __tablename__ = "online_events"
    __table_args__ = (
        CheckConstraint("revenue IS NULL OR revenue >= 0", name="ck_online_event_revenue"),
        CheckConstraint("quantity IS NULL OR quantity >= 0", name="ck_online_event_quantity"),
    )

    event_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"), nullable=False, index=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    event_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    item_id: Mapped[str | None] = mapped_column(ForeignKey("items.item_id"), index=True)
    session_id: Mapped[str | None] = mapped_column(String(255))
    recommendation_request_id: Mapped[str | None] = mapped_column(
        ForeignKey("recommendation_requests.recommendation_request_id")
    )
    impression_id: Mapped[str | None] = mapped_column(
        ForeignKey("recommendation_impressions.impression_id")
    )
    promotion_decision_id: Mapped[str | None] = mapped_column(
        ForeignKey("promotion_decisions.promotion_decision_id")
    )
    experiment_id: Mapped[str | None] = mapped_column(ForeignKey("experiments.experiment_id"))
    variant_id: Mapped[str | None] = mapped_column(ForeignKey("experiment_variants.variant_id"))
    order_id: Mapped[str | None] = mapped_column(String(255))
    revenue: Mapped[float | None] = mapped_column(Numeric(14, 2))
    quantity: Mapped[int | None] = mapped_column(Integer)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict
    )
    replay_run_id: Mapped[str | None] = mapped_column(String(64), index=True)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class EventIngestionRejection(Base):
    __tablename__ = "event_ingestion_rejections"

    rejection_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    event_id: Mapped[str | None] = mapped_column(String(128), index=True)
    reason: Mapped[str] = mapped_column(String(255), nullable=False)
    source_values: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    rejected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class AttributionResult(Base):
    __tablename__ = "attribution_results"
    __table_args__ = (
        UniqueConstraint("event_id", "attribution_type", name="uq_event_attribution_type"),
    )

    attribution_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    event_id: Mapped[str] = mapped_column(
        ForeignKey("online_events.event_id", ondelete="CASCADE"), nullable=False, index=True
    )
    attribution_type: Mapped[str] = mapped_column(String(64), nullable=False)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"), nullable=False, index=True)
    item_id: Mapped[str | None] = mapped_column(ForeignKey("items.item_id"), index=True)
    recommendation_request_id: Mapped[str | None] = mapped_column(
        ForeignKey("recommendation_requests.recommendation_request_id"), index=True
    )
    experiment_id: Mapped[str | None] = mapped_column(ForeignKey("experiments.experiment_id"))
    variant_id: Mapped[str | None] = mapped_column(ForeignKey("experiment_variants.variant_id"))
    impression_id: Mapped[str | None] = mapped_column(
        ForeignKey("recommendation_impressions.impression_id")
    )
    promotion_decision_id: Mapped[str | None] = mapped_column(
        ForeignKey("promotion_decisions.promotion_decision_id")
    )
    rule: Mapped[str] = mapped_column(String(128), nullable=False)
    window_seconds: Mapped[int] = mapped_column(Integer, nullable=False)
    revenue: Mapped[float] = mapped_column(Numeric(14, 2), nullable=False, default=0)
    promotion_cost: Mapped[float] = mapped_column(Numeric(14, 2), nullable=False, default=0)
    configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    attributed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class ExperimentAnalysis(Base):
    __tablename__ = "experiment_analyses"

    analysis_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.experiment_id", ondelete="CASCADE"), nullable=False, index=True
    )
    analysis_type: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    summary: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    artifact_path: Mapped[str | None] = mapped_column(Text)
    artifact_checksum: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class ReplayRun(Base):
    __tablename__ = "replay_runs"

    replay_run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_version_id: Mapped[str] = mapped_column(
        ForeignKey("dataset_versions.dataset_version_id"), nullable=False, index=True
    )
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.experiment_id"), nullable=False, index=True
    )
    status: Mapped[ReplayStatus] = mapped_column(
        Enum(ReplayStatus, name="replay_status", values_callable=_enum_values), nullable=False
    )
    source_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    source_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    processed_event_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_event_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    request_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_event_id: Mapped[str | None] = mapped_column(String(128))
    last_event_timestamp: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    checkpoint: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    error_message: Mapped[str | None] = mapped_column(Text)
    artifact_path: Mapped[str | None] = mapped_column(Text)
    artifact_checksum: Mapped[str | None] = mapped_column(String(64))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

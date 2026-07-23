"""Milestone 8 monitoring, orchestration, promotion, and shadow metadata."""

from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from nudgeiq.database.base import Base


class RunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    COMPLETED_WITH_WARNINGS = "completed_with_warnings"


class AlertStatus(StrEnum):
    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"
    SUPPRESSED = "suppressed"


class PromotionDecisionStatus(StrEnum):
    PROMOTE = "promote"
    REJECT = "reject"
    SHADOW_ONLY = "shadow_only"
    MANUAL_REVIEW = "manual_review"
    INSUFFICIENT_DATA = "insufficient_data"


class ShadowDeploymentStatus(StrEnum):
    DRAFT = "draft"
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class ReferenceProfileStatus(StrEnum):
    CANDIDATE = "candidate"
    ACTIVE = "active"
    ARCHIVED = "archived"
    REJECTED = "rejected"


class MonitoringRun(Base):
    __tablename__ = "monitoring_runs"

    monitoring_run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    monitoring_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    dataset_version_id: Mapped[str | None] = mapped_column(String(64), index=True)
    model_version_id: Mapped[str | None] = mapped_column(String(64), index=True)
    policy_version_id: Mapped[str | None] = mapped_column(String(64), index=True)
    experiment_id: Mapped[str | None] = mapped_column(String(64), index=True)
    replay_run_id: Mapped[str | None] = mapped_column(String(64), index=True)
    reference_window_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    reference_window_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    current_window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    current_window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    artifact_path: Mapped[str | None] = mapped_column(Text)
    artifact_checksum: Mapped[str | None] = mapped_column(String(64))
    configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    summary: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class MonitoringMetric(Base):
    __tablename__ = "monitoring_metrics"
    __table_args__ = (
        UniqueConstraint(
            "monitoring_run_id",
            "metric_name",
            "segment",
            name="uq_monitoring_metric_run_name_segment",
        ),
    )

    metric_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    monitoring_run_id: Mapped[str] = mapped_column(
        ForeignKey("monitoring_runs.monitoring_run_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    metric_name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    metric_value: Mapped[float | None] = mapped_column(Float)
    threshold: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    segment: Mapped[str] = mapped_column(String(128), nullable=False, default="all")
    sample_size: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict
    )
    calculated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class Alert(Base):
    __tablename__ = "alerts"

    alert_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    monitoring_run_id: Mapped[str] = mapped_column(
        ForeignKey("monitoring_runs.monitoring_run_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    deduplication_key: Mapped[str] = mapped_column(String(255), nullable=False)
    alert_type: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    metric_name: Mapped[str] = mapped_column(String(128), nullable=False)
    observed_value: Mapped[float | None] = mapped_column(Float)
    threshold: Mapped[float | None] = mapped_column(Float)
    model_version_id: Mapped[str | None] = mapped_column(String(64))
    policy_version_id: Mapped[str | None] = mapped_column(String(64))
    experiment_id: Mapped[str | None] = mapped_column(String(64))
    first_detected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_detected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    suppressed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    suppressed_by: Mapped[str | None] = mapped_column(String(128))
    suppression_reason: Mapped[str | None] = mapped_column(Text)
    suppression_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict
    )


class PipelineRun(Base):
    __tablename__ = "pipeline_runs"

    pipeline_run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    pipeline_name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    prefect_flow_run_id: Mapped[str | None] = mapped_column(String(64), index=True)
    trigger_type: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    dataset_version_id: Mapped[str | None] = mapped_column(String(64))
    source_model_version_id: Mapped[str | None] = mapped_column(String(64))
    candidate_model_version_id: Mapped[str | None] = mapped_column(String(64))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    result: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class ModelPromotionDecision(Base):
    __tablename__ = "model_promotion_decisions"

    promotion_decision_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    candidate_model_version_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    incumbent_model_version_id: Mapped[str | None] = mapped_column(String(64), index=True)
    model_type: Mapped[str] = mapped_column(String(64), nullable=False)
    decision: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    decision_reason: Mapped[str] = mapped_column(Text, nullable=False)
    gates: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    comparison_metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    artifact_path: Mapped[str | None] = mapped_column(Text)
    artifact_checksum: Mapped[str | None] = mapped_column(String(64))
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    approved_by: Mapped[str | None] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class ShadowDeployment(Base):
    __tablename__ = "shadow_deployments"

    shadow_deployment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_family: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    active_model_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    shadow_model_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    active_retrieval_configuration_id: Mapped[str] = mapped_column(String(64), nullable=False)
    shadow_retrieval_configuration_id: Mapped[str] = mapped_column(String(64), nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    traffic_basis_points: Mapped[int] = mapped_column(Integer, nullable=False, default=10_000)
    eligibility_configuration: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict
    )
    start_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    end_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class DriftReferenceProfile(Base):
    __tablename__ = "drift_reference_profiles"

    reference_profile_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_version_id: Mapped[str] = mapped_column(
        ForeignKey("model_versions.model_version_id"), nullable=False, index=True
    )
    feature_set_version: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_version_id: Mapped[str] = mapped_column(
        ForeignKey("dataset_versions.dataset_version_id"), nullable=False, index=True
    )
    source_split: Mapped[str] = mapped_column(String(32), nullable=False)
    reference_window_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    reference_window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    extraction_configuration: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict
    )
    comparison: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    sample_size: Mapped[int] = mapped_column(Integer, nullable=False)
    artifact_path: Mapped[str] = mapped_column(Text, nullable=False)
    artifact_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    schema_version: Mapped[str] = mapped_column(String(64), nullable=False)
    code_version: Mapped[str | None] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    approved_by: Mapped[str | None] = mapped_column(String(128))
    rejected_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    rejected_by: Mapped[str | None] = mapped_column(String(128))
    rejection_reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class ShadowRun(Base):
    __tablename__ = "shadow_runs"

    shadow_run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    shadow_deployment_id: Mapped[str | None] = mapped_column(
        ForeignKey("shadow_deployments.shadow_deployment_id"), index=True
    )
    recommendation_request_id: Mapped[str | None] = mapped_column(String(64), index=True)
    active_model_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    shadow_model_version_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    active_retrieval_configuration_id: Mapped[str | None] = mapped_column(String(64))
    shadow_retrieval_configuration_id: Mapped[str | None] = mapped_column(String(64))
    active_ranking_model_version_id: Mapped[str | None] = mapped_column(String(64))
    shadow_ranking_model_version_id: Mapped[str | None] = mapped_column(String(64))
    shown_to_user: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    active_output: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    shadow_output: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    error_message: Mapped[str | None] = mapped_column(Text)
    artifact_path: Mapped[str | None] = mapped_column(Text)
    artifact_checksum: Mapped[str | None] = mapped_column(String(64))
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class FeatureSnapshot(Base):
    """Bounded pre-decision feature values used for operational drift monitoring."""

    __tablename__ = "feature_snapshots"
    __table_args__ = (
        UniqueConstraint(
            "recommendation_request_id",
            "model_version_id",
            "entity_id",
            name="uq_feature_snapshot_request_model_entity",
        ),
    )

    feature_snapshot_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    recommendation_request_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    model_version_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    entity_id: Mapped[str] = mapped_column(String(128), nullable=False)
    feature_set_version: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    feature_registry_version: Mapped[str] = mapped_column(String(64), nullable=False)
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    feature_order: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    features: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    feature_types: Mapped[dict[str, str]] = mapped_column(JSONB, nullable=False)
    missing_indicators: Mapped[dict[str, bool]] = mapped_column(JSONB, nullable=False)
    default_indicators: Mapped[dict[str, bool]] = mapped_column(JSONB, nullable=False)
    prediction_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    schema_version: Mapped[str] = mapped_column(String(64), nullable=False)
    snapshot_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    captured_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )


class RecommendationCandidate(Base):
    """Bounded retrieval evidence; candidates are deliberately not impressions."""

    __tablename__ = "recommendation_candidates"
    __table_args__ = (
        UniqueConstraint(
            "recommendation_request_id",
            "item_id",
            name="uq_recommendation_candidate_request_item",
        ),
    )

    recommendation_candidate_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    recommendation_request_id: Mapped[str] = mapped_column(
        ForeignKey("recommendation_requests.recommendation_request_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    item_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    candidate_rank: Mapped[int] = mapped_column(Integer, nullable=False)
    retrieval_sources: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    source_ranks: Mapped[dict[str, int]] = mapped_column(JSONB, nullable=False)
    source_scores: Mapped[dict[str, float]] = mapped_column(JSONB, nullable=False)
    source_model_versions: Mapped[dict[str, str]] = mapped_column(JSONB, nullable=False)
    retrieval_configuration_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    eligible: Mapped[bool] = mapped_column(Boolean, nullable=False)
    popularity_profile_version: Mapped[str] = mapped_column(String(128), nullable=False)
    popularity_band: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )

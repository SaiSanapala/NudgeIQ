"""Persistence metadata for offline recommendation artifacts and evaluations."""

from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import DateTime, Enum, ForeignKey, Integer, Numeric, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from nudgeiq.database.base import Base


def _enum_values(enum_type: type[StrEnum]) -> list[str]:
    return [member.value for member in enum_type]


class TrainingStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ModelVersion(Base):
    __tablename__ = "model_versions"

    model_version_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    model_type: Mapped[str] = mapped_column(String(128), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(128), nullable=False)
    dataset_version_id: Mapped[str] = mapped_column(
        ForeignKey("dataset_versions.dataset_version_id"), nullable=False, index=True
    )
    split_configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    artifact_path: Mapped[str | None] = mapped_column(Text)
    artifact_checksum: Mapped[str | None] = mapped_column(String(64))
    configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    training_started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    training_completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    training_status: Mapped[TrainingStatus] = mapped_column(
        Enum(TrainingStatus, name="training_status", values_callable=_enum_values), nullable=False
    )
    training_event_count: Mapped[int] = mapped_column(Integer, nullable=False)
    training_user_count: Mapped[int] = mapped_column(Integer, nullable=False)
    training_item_count: Mapped[int] = mapped_column(Integer, nullable=False)
    schema_version: Mapped[str] = mapped_column(String(64), nullable=False, default="v1")
    code_version: Mapped[str | None] = mapped_column(String(128))
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class EvaluationResult(Base):
    __tablename__ = "evaluation_results"

    evaluation_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    model_version_id: Mapped[str] = mapped_column(
        ForeignKey("model_versions.model_version_id"), nullable=False, index=True
    )
    dataset_version_id: Mapped[str] = mapped_column(
        ForeignKey("dataset_versions.dataset_version_id"), nullable=False, index=True
    )
    evaluated_split: Mapped[str] = mapped_column(String(32), nullable=False)
    metric_name: Mapped[str] = mapped_column(String(128), nullable=False)
    metric_k: Mapped[int | None] = mapped_column(Integer)
    metric_value: Mapped[float] = mapped_column(Numeric(18, 8), nullable=False)
    user_segment: Mapped[str] = mapped_column(String(128), nullable=False, default="all")
    sample_size: Mapped[int] = mapped_column(Integer, nullable=False)
    evaluation_configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    evaluated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class RetrievalConfiguration(Base):
    """Checksummed, versioned composition of offline candidate sources."""

    __tablename__ = "retrieval_configurations"

    retrieval_configuration_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    dataset_version_id: Mapped[str] = mapped_column(
        ForeignKey("dataset_versions.dataset_version_id"), nullable=False, index=True
    )
    split_configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    source_model_versions: Mapped[dict[str, str]] = mapped_column(JSONB, nullable=False)
    configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    artifact_path: Mapped[str | None] = mapped_column(Text)
    artifact_checksum: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[TrainingStatus] = mapped_column(
        Enum(TrainingStatus, name="training_status", values_callable=_enum_values), nullable=False
    )
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class AnalysisRun(Base):
    """Small registry record for tuning and ablation artifacts, not candidate-level data."""

    __tablename__ = "analysis_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    dataset_version_id: Mapped[str] = mapped_column(
        ForeignKey("dataset_versions.dataset_version_id"), nullable=False, index=True
    )
    evaluated_split: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[TrainingStatus] = mapped_column(
        Enum(TrainingStatus, name="training_status", values_callable=_enum_values), nullable=False
    )
    configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    summary: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    artifact_path: Mapped[str | None] = mapped_column(Text)
    artifact_checksum: Mapped[str | None] = mapped_column(String(64))
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class RankingDatasetVersion(Base):
    """Registry metadata for a checksummed, row-level Parquet ranking dataset."""

    __tablename__ = "ranking_dataset_versions"

    ranking_dataset_version_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_version_id: Mapped[str] = mapped_column(
        ForeignKey("dataset_versions.dataset_version_id"), nullable=False, index=True
    )
    retrieval_configuration_id: Mapped[str] = mapped_column(
        ForeignKey("retrieval_configurations.retrieval_configuration_id"),
        nullable=False,
        index=True,
    )
    feature_set_version: Mapped[str] = mapped_column(String(64), nullable=False)
    artifact_path: Mapped[str | None] = mapped_column(Text)
    artifact_checksum: Mapped[str | None] = mapped_column(String(64))
    configuration: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    summary: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    status: Mapped[TrainingStatus] = mapped_column(
        Enum(TrainingStatus, name="training_status", values_callable=_enum_values), nullable=False
    )
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

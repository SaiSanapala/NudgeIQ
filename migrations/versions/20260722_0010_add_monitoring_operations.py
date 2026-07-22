"""Add monitoring, pipeline, promotion, and shadow metadata.

Revision ID: 20260722_0010
Revises: 20260722_0009
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20260722_0010"
down_revision: str | None = "20260722_0009"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    jsonb = postgresql.JSONB(astext_type=sa.Text())
    op.create_table(
        "monitoring_runs",
        sa.Column("monitoring_run_id", sa.String(64), primary_key=True),
        sa.Column("monitoring_type", sa.String(64), nullable=False),
        sa.Column("dataset_version_id", sa.String(64)),
        sa.Column("model_version_id", sa.String(64)),
        sa.Column("policy_version_id", sa.String(64)),
        sa.Column("experiment_id", sa.String(64)),
        sa.Column("replay_run_id", sa.String(64)),
        sa.Column("reference_window_start", sa.DateTime(timezone=True)),
        sa.Column("reference_window_end", sa.DateTime(timezone=True)),
        sa.Column("current_window_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("current_window_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("artifact_path", sa.Text()),
        sa.Column("artifact_checksum", sa.String(64)),
        sa.Column("configuration", jsonb, nullable=False),
        sa.Column("summary", jsonb, nullable=False),
        sa.Column("error_message", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
    )
    for column in (
        "monitoring_type",
        "dataset_version_id",
        "model_version_id",
        "policy_version_id",
        "experiment_id",
        "replay_run_id",
        "status",
    ):
        op.create_index(f"ix_monitoring_runs_{column}", "monitoring_runs", [column])
    op.create_table(
        "monitoring_metrics",
        sa.Column("metric_id", sa.String(64), primary_key=True),
        sa.Column("monitoring_run_id", sa.String(64), nullable=False),
        sa.Column("metric_name", sa.String(128), nullable=False),
        sa.Column("metric_value", sa.Float()),
        sa.Column("threshold", sa.Float()),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("severity", sa.String(16), nullable=False),
        sa.Column("segment", sa.String(128), nullable=False),
        sa.Column("sample_size", sa.Integer(), nullable=False),
        sa.Column("metadata", jsonb, nullable=False),
        sa.Column("calculated_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(
            ["monitoring_run_id"], ["monitoring_runs.monitoring_run_id"], ondelete="CASCADE"
        ),
        sa.UniqueConstraint(
            "monitoring_run_id",
            "metric_name",
            "segment",
            name="uq_monitoring_metric_run_name_segment",
        ),
    )
    op.create_index(
        "ix_monitoring_metrics_monitoring_run_id", "monitoring_metrics", ["monitoring_run_id"]
    )
    op.create_index("ix_monitoring_metrics_metric_name", "monitoring_metrics", ["metric_name"])
    op.create_table(
        "alerts",
        sa.Column("alert_id", sa.String(64), primary_key=True),
        sa.Column("monitoring_run_id", sa.String(64), nullable=False),
        sa.Column("deduplication_key", sa.String(255), nullable=False),
        sa.Column("alert_type", sa.String(64), nullable=False),
        sa.Column("severity", sa.String(16), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("title", sa.String(255), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("metric_name", sa.String(128), nullable=False),
        sa.Column("observed_value", sa.Float()),
        sa.Column("threshold", sa.Float()),
        sa.Column("model_version_id", sa.String(64)),
        sa.Column("policy_version_id", sa.String(64)),
        sa.Column("experiment_id", sa.String(64)),
        sa.Column("first_detected_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_detected_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("acknowledged_at", sa.DateTime(timezone=True)),
        sa.Column("resolved_at", sa.DateTime(timezone=True)),
        sa.Column("metadata", jsonb, nullable=False),
        sa.ForeignKeyConstraint(
            ["monitoring_run_id"], ["monitoring_runs.monitoring_run_id"], ondelete="CASCADE"
        ),
    )
    for column in ("monitoring_run_id", "severity", "status"):
        op.create_index(f"ix_alerts_{column}", "alerts", [column])
    op.create_table(
        "pipeline_runs",
        sa.Column("pipeline_run_id", sa.String(64), primary_key=True),
        sa.Column("pipeline_name", sa.String(128), nullable=False),
        sa.Column("prefect_flow_run_id", sa.String(64)),
        sa.Column("trigger_type", sa.String(32), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("dataset_version_id", sa.String(64)),
        sa.Column("source_model_version_id", sa.String(64)),
        sa.Column("candidate_model_version_id", sa.String(64)),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("retry_count", sa.Integer(), nullable=False),
        sa.Column("configuration", jsonb, nullable=False),
        sa.Column("result", jsonb, nullable=False),
        sa.Column("error_message", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
    )
    for column in ("pipeline_name", "prefect_flow_run_id", "status"):
        op.create_index(f"ix_pipeline_runs_{column}", "pipeline_runs", [column])
    op.create_table(
        "model_promotion_decisions",
        sa.Column("promotion_decision_id", sa.String(64), primary_key=True),
        sa.Column("candidate_model_version_id", sa.String(64), nullable=False),
        sa.Column("incumbent_model_version_id", sa.String(64)),
        sa.Column("model_type", sa.String(64), nullable=False),
        sa.Column("decision", sa.String(32), nullable=False),
        sa.Column("decision_reason", sa.Text(), nullable=False),
        sa.Column("gates", jsonb, nullable=False),
        sa.Column("comparison_metrics", jsonb, nullable=False),
        sa.Column("artifact_path", sa.Text()),
        sa.Column("artifact_checksum", sa.String(64)),
        sa.Column("approved_at", sa.DateTime(timezone=True)),
        sa.Column("approved_by", sa.String(128)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
    )
    for column in ("candidate_model_version_id", "incumbent_model_version_id", "decision"):
        op.create_index(
            f"ix_model_promotion_decisions_{column}", "model_promotion_decisions", [column]
        )
    op.create_table(
        "shadow_runs",
        sa.Column("shadow_run_id", sa.String(64), primary_key=True),
        sa.Column("recommendation_request_id", sa.String(64)),
        sa.Column("active_model_version_id", sa.String(64), nullable=False),
        sa.Column("shadow_model_version_id", sa.String(64), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("active_output", jsonb, nullable=False),
        sa.Column("shadow_output", jsonb, nullable=False),
        sa.Column("metrics", jsonb, nullable=False),
        sa.Column("latency_ms", sa.Float()),
        sa.Column("error_message", sa.Text()),
        sa.Column("artifact_path", sa.Text()),
        sa.Column("artifact_checksum", sa.String(64)),
        sa.Column("generated_at", sa.DateTime(timezone=True), nullable=False),
    )
    for column in ("recommendation_request_id", "shadow_model_version_id", "status"):
        op.create_index(f"ix_shadow_runs_{column}", "shadow_runs", [column])


def downgrade() -> None:
    for table in (
        "shadow_runs",
        "model_promotion_decisions",
        "pipeline_runs",
        "alerts",
        "monitoring_metrics",
        "monitoring_runs",
    ):
        op.drop_table(table)

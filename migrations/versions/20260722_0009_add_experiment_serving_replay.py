"""Add experiment assignment, online serving, attribution, and replay records.

Revision ID: 20260722_0009
Revises: 20260722_0008
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20260722_0009"
down_revision: str | None = "20260722_0008"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    experiment_status = postgresql.ENUM(
        "draft",
        "scheduled",
        "active",
        "paused",
        "completed",
        "cancelled",
        name="experiment_status",
        create_type=False,
    )
    replay_status = postgresql.ENUM(
        "pending",
        "running",
        "completed",
        "failed",
        "cancelled",
        "completed_with_errors",
        name="replay_status",
        create_type=False,
    )
    experiment_status.create(op.get_bind(), checkfirst=True)
    replay_status.create(op.get_bind(), checkfirst=True)
    jsonb = postgresql.JSONB(astext_type=sa.Text())
    op.create_table(
        "experiments",
        sa.Column("experiment_id", sa.String(64), primary_key=True),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("hypothesis", sa.Text(), nullable=False),
        sa.Column("unit_of_randomization", sa.String(32), nullable=False),
        sa.Column("assignment_salt", sa.String(255), nullable=False),
        sa.Column("exclusion_group", sa.String(128)),
        sa.Column("priority", sa.Integer(), nullable=False),
        sa.Column("primary_metric", sa.String(128), nullable=False),
        sa.Column("secondary_metrics", jsonb, nullable=False),
        sa.Column("guardrails", jsonb, nullable=False),
        sa.Column("eligibility_rules", jsonb, nullable=False),
        sa.Column("attribution_configuration", jsonb, nullable=False),
        sa.Column("configuration", jsonb, nullable=False),
        sa.Column("source", sa.String(128), nullable=False),
        sa.Column("metadata", jsonb, nullable=False),
        sa.Column("status", experiment_status, nullable=False),
        sa.Column("start_at", sa.DateTime(timezone=True)),
        sa.Column("end_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
    )
    op.create_index("ix_experiments_exclusion_group", "experiments", ["exclusion_group"])
    op.create_table(
        "experiment_variants",
        sa.Column("variant_id", sa.String(64), primary_key=True),
        sa.Column("experiment_id", sa.String(64), nullable=False),
        sa.Column("name", sa.String(128), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("allocation_basis_points", sa.Integer(), nullable=False),
        sa.Column("is_control", sa.Boolean(), nullable=False),
        sa.Column("retrieval_configuration_id", sa.String(64)),
        sa.Column("ranking_model_version_id", sa.String(64)),
        sa.Column("uplift_model_version_id", sa.String(64)),
        sa.Column("targeting_policy_version_id", sa.String(64)),
        sa.Column("promotion_enabled", sa.Boolean(), nullable=False),
        sa.Column("configuration", jsonb, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(
            ["experiment_id"], ["experiments.experiment_id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["retrieval_configuration_id"],
            ["retrieval_configurations.retrieval_configuration_id"],
        ),
        sa.ForeignKeyConstraint(["ranking_model_version_id"], ["model_versions.model_version_id"]),
        sa.ForeignKeyConstraint(["uplift_model_version_id"], ["model_versions.model_version_id"]),
        sa.ForeignKeyConstraint(
            ["targeting_policy_version_id"],
            ["targeting_policy_versions.targeting_policy_version_id"],
        ),
        sa.UniqueConstraint("experiment_id", "name", name="uq_experiment_variant_name"),
        sa.CheckConstraint(
            "allocation_basis_points >= 0 AND allocation_basis_points <= 10000",
            name="ck_variant_allocation_basis_points",
        ),
    )
    op.create_index(
        "ix_experiment_variants_experiment_id", "experiment_variants", ["experiment_id"]
    )
    op.create_table(
        "experiment_assignments",
        sa.Column("assignment_id", sa.String(64), primary_key=True),
        sa.Column("experiment_id", sa.String(64), nullable=False),
        sa.Column("variant_id", sa.String(64), nullable=False),
        sa.Column("user_id", sa.String(255), nullable=False),
        sa.Column("bucket", sa.Integer(), nullable=False),
        sa.Column("eligibility_snapshot", jsonb, nullable=False),
        sa.Column("assignment_version", sa.String(64), nullable=False),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("metadata", jsonb, nullable=False),
        sa.Column("assigned_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(
            ["experiment_id"], ["experiments.experiment_id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["variant_id"], ["experiment_variants.variant_id"]),
        sa.ForeignKeyConstraint(["user_id"], ["users.user_id"]),
        sa.UniqueConstraint("experiment_id", "user_id", name="uq_experiment_assignment_user"),
        sa.CheckConstraint("bucket >= 0 AND bucket < 10000", name="ck_assignment_bucket"),
    )
    for name, columns in (
        ("ix_experiment_assignments_experiment_id", ["experiment_id"]),
        ("ix_experiment_assignments_variant_id", ["variant_id"]),
        ("ix_experiment_assignments_user_id", ["user_id"]),
    ):
        op.create_index(name, "experiment_assignments", columns)
    op.create_table(
        "recommendation_requests",
        sa.Column("recommendation_request_id", sa.String(64), primary_key=True),
        sa.Column("idempotency_key", sa.String(255)),
        sa.Column("user_id", sa.String(255), nullable=False),
        sa.Column("experiment_id", sa.String(64)),
        sa.Column("variant_id", sa.String(64)),
        sa.Column("assignment_id", sa.String(64)),
        sa.Column("retrieval_configuration_id", sa.String(64)),
        sa.Column("ranking_model_version_id", sa.String(64)),
        sa.Column("uplift_model_version_id", sa.String(64)),
        sa.Column("targeting_policy_version_id", sa.String(64)),
        sa.Column("session_id", sa.String(255)),
        sa.Column("requested_limit", sa.Integer(), nullable=False),
        sa.Column("candidate_count", sa.Integer(), nullable=False),
        sa.Column("returned_count", sa.Integer(), nullable=False),
        sa.Column("context", jsonb, nullable=False),
        sa.Column("fallback_reason", sa.String(255)),
        sa.Column("cache_status", sa.String(32), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("error_code", sa.String(128)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(["user_id"], ["users.user_id"]),
        sa.ForeignKeyConstraint(["experiment_id"], ["experiments.experiment_id"]),
        sa.ForeignKeyConstraint(["variant_id"], ["experiment_variants.variant_id"]),
        sa.ForeignKeyConstraint(["assignment_id"], ["experiment_assignments.assignment_id"]),
        sa.UniqueConstraint("idempotency_key", name="uq_recommendation_request_idempotency"),
        sa.CheckConstraint("requested_limit > 0", name="ck_recommendation_request_limit"),
        sa.CheckConstraint(
            "candidate_count >= 0 AND returned_count >= 0 AND returned_count <= candidate_count",
            name="ck_recommendation_request_counts",
        ),
    )
    op.create_index("ix_recommendation_requests_user_id", "recommendation_requests", ["user_id"])
    op.create_index(
        "ix_recommendation_requests_created_at", "recommendation_requests", ["created_at"]
    )
    op.create_table(
        "recommendation_impressions",
        sa.Column("impression_id", sa.String(64), primary_key=True),
        sa.Column("recommendation_request_id", sa.String(64), nullable=False),
        sa.Column("user_id", sa.String(255), nullable=False),
        sa.Column("item_id", sa.String(255), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column("experiment_id", sa.String(64)),
        sa.Column("variant_id", sa.String(64)),
        sa.Column("model_version_id", sa.String(64)),
        sa.Column("retrieval_sources", jsonb, nullable=False),
        sa.Column("source_scores", jsonb, nullable=False),
        sa.Column("source_ranks", jsonb, nullable=False),
        sa.Column("provenance", jsonb, nullable=False),
        sa.Column("metadata", jsonb, nullable=False),
        sa.Column("displayed_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(
            ["recommendation_request_id"],
            ["recommendation_requests.recommendation_request_id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.user_id"]),
        sa.ForeignKeyConstraint(["item_id"], ["items.item_id"]),
        sa.ForeignKeyConstraint(["experiment_id"], ["experiments.experiment_id"]),
        sa.ForeignKeyConstraint(["variant_id"], ["experiment_variants.variant_id"]),
        sa.UniqueConstraint(
            "recommendation_request_id", "item_id", name="uq_request_impression_item"
        ),
        sa.CheckConstraint("rank > 0", name="ck_impression_rank"),
    )
    for name, columns in (
        ("ix_recommendation_impressions_recommendation_request_id", ["recommendation_request_id"]),
        ("ix_recommendation_impressions_user_id", ["user_id"]),
        ("ix_recommendation_impressions_item_id", ["item_id"]),
        ("ix_recommendation_impressions_displayed_at", ["displayed_at"]),
    ):
        op.create_index(name, "recommendation_impressions", columns)
    op.create_table(
        "promotion_decisions",
        sa.Column("promotion_decision_id", sa.String(64), primary_key=True),
        sa.Column("recommendation_request_id", sa.String(64), nullable=False),
        sa.Column("user_id", sa.String(255), nullable=False),
        sa.Column("experiment_id", sa.String(64)),
        sa.Column("variant_id", sa.String(64)),
        sa.Column("promotion_id", sa.String(128)),
        sa.Column("offered", sa.Boolean(), nullable=False),
        sa.Column("reason", sa.String(255), nullable=False),
        sa.Column("uplift_model_version_id", sa.String(64)),
        sa.Column("targeting_policy_version_id", sa.String(64)),
        sa.Column("estimated_uplift", sa.Float()),
        sa.Column("expected_incremental_revenue", sa.Float()),
        sa.Column("expected_cost", sa.Float()),
        sa.Column("expected_incremental_profit", sa.Float()),
        sa.Column("configuration", jsonb, nullable=False),
        sa.Column("metadata", jsonb, nullable=False),
        sa.Column("decided_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(
            ["recommendation_request_id"],
            ["recommendation_requests.recommendation_request_id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.user_id"]),
        sa.ForeignKeyConstraint(["experiment_id"], ["experiments.experiment_id"]),
        sa.ForeignKeyConstraint(["variant_id"], ["experiment_variants.variant_id"]),
        sa.UniqueConstraint("recommendation_request_id", name="uq_promotion_decision_request"),
    )
    op.create_index("ix_promotion_decisions_user_id", "promotion_decisions", ["user_id"])
    op.create_index("ix_promotion_decisions_decided_at", "promotion_decisions", ["decided_at"])
    op.create_table(
        "online_events",
        sa.Column("event_id", sa.String(128), primary_key=True),
        sa.Column("user_id", sa.String(255), nullable=False),
        sa.Column("event_type", sa.String(64), nullable=False),
        sa.Column("event_timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("item_id", sa.String(255)),
        sa.Column("session_id", sa.String(255)),
        sa.Column("recommendation_request_id", sa.String(64)),
        sa.Column("impression_id", sa.String(64)),
        sa.Column("promotion_decision_id", sa.String(64)),
        sa.Column("experiment_id", sa.String(64)),
        sa.Column("variant_id", sa.String(64)),
        sa.Column("order_id", sa.String(255)),
        sa.Column("revenue", sa.Numeric(14, 2)),
        sa.Column("quantity", sa.Integer()),
        sa.Column("metadata", jsonb, nullable=False),
        sa.Column("replay_run_id", sa.String(64)),
        sa.Column("ingested_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(["user_id"], ["users.user_id"]),
        sa.ForeignKeyConstraint(["item_id"], ["items.item_id"]),
        sa.ForeignKeyConstraint(
            ["recommendation_request_id"],
            ["recommendation_requests.recommendation_request_id"],
        ),
        sa.ForeignKeyConstraint(["impression_id"], ["recommendation_impressions.impression_id"]),
        sa.ForeignKeyConstraint(
            ["promotion_decision_id"], ["promotion_decisions.promotion_decision_id"]
        ),
        sa.ForeignKeyConstraint(["experiment_id"], ["experiments.experiment_id"]),
        sa.ForeignKeyConstraint(["variant_id"], ["experiment_variants.variant_id"]),
        sa.CheckConstraint("revenue IS NULL OR revenue >= 0", name="ck_online_event_revenue"),
        sa.CheckConstraint("quantity IS NULL OR quantity >= 0", name="ck_online_event_quantity"),
    )
    for name, columns in (
        ("ix_online_events_user_id", ["user_id"]),
        ("ix_online_events_event_type", ["event_type"]),
        ("ix_online_events_item_id", ["item_id"]),
        ("ix_online_events_replay_run_id", ["replay_run_id"]),
        ("ix_online_events_user_item_timestamp", ["user_id", "item_id", "event_timestamp"]),
    ):
        op.create_index(name, "online_events", columns)
    op.create_table(
        "event_ingestion_rejections",
        sa.Column("rejection_id", sa.String(64), primary_key=True),
        sa.Column("event_id", sa.String(128)),
        sa.Column("reason", sa.String(255), nullable=False),
        sa.Column("source_values", jsonb, nullable=False),
        sa.Column("rejected_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
    )
    op.create_index(
        "ix_event_ingestion_rejections_event_id", "event_ingestion_rejections", ["event_id"]
    )
    op.create_table(
        "attribution_results",
        sa.Column("attribution_id", sa.String(64), primary_key=True),
        sa.Column("event_id", sa.String(128), nullable=False),
        sa.Column("attribution_type", sa.String(64), nullable=False),
        sa.Column("user_id", sa.String(255), nullable=False),
        sa.Column("item_id", sa.String(255)),
        sa.Column("recommendation_request_id", sa.String(64)),
        sa.Column("experiment_id", sa.String(64)),
        sa.Column("variant_id", sa.String(64)),
        sa.Column("impression_id", sa.String(64)),
        sa.Column("promotion_decision_id", sa.String(64)),
        sa.Column("rule", sa.String(128), nullable=False),
        sa.Column("window_seconds", sa.Integer(), nullable=False),
        sa.Column("revenue", sa.Numeric(14, 2), nullable=False),
        sa.Column("promotion_cost", sa.Numeric(14, 2), nullable=False),
        sa.Column("configuration", jsonb, nullable=False),
        sa.Column("attributed_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(["event_id"], ["online_events.event_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.user_id"]),
        sa.ForeignKeyConstraint(["item_id"], ["items.item_id"]),
        sa.ForeignKeyConstraint(
            ["recommendation_request_id"],
            ["recommendation_requests.recommendation_request_id"],
        ),
        sa.ForeignKeyConstraint(["experiment_id"], ["experiments.experiment_id"]),
        sa.ForeignKeyConstraint(["variant_id"], ["experiment_variants.variant_id"]),
        sa.ForeignKeyConstraint(["impression_id"], ["recommendation_impressions.impression_id"]),
        sa.ForeignKeyConstraint(
            ["promotion_decision_id"], ["promotion_decisions.promotion_decision_id"]
        ),
        sa.UniqueConstraint("event_id", "attribution_type", name="uq_event_attribution_type"),
    )
    op.create_index("ix_attribution_results_event_id", "attribution_results", ["event_id"])
    op.create_index("ix_attribution_results_user_id", "attribution_results", ["user_id"])
    op.create_index("ix_attribution_results_item_id", "attribution_results", ["item_id"])
    op.create_index(
        "ix_attribution_results_recommendation_request_id",
        "attribution_results",
        ["recommendation_request_id"],
    )
    op.create_table(
        "experiment_analyses",
        sa.Column("analysis_id", sa.String(64), primary_key=True),
        sa.Column("experiment_id", sa.String(64), nullable=False),
        sa.Column("analysis_type", sa.String(32), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("summary", jsonb, nullable=False),
        sa.Column("artifact_path", sa.Text()),
        sa.Column("artifact_checksum", sa.String(64)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(
            ["experiment_id"], ["experiments.experiment_id"], ondelete="CASCADE"
        ),
    )
    op.create_index(
        "ix_experiment_analyses_experiment_id", "experiment_analyses", ["experiment_id"]
    )
    op.create_table(
        "replay_runs",
        sa.Column("replay_run_id", sa.String(64), primary_key=True),
        sa.Column("dataset_version_id", sa.String(64), nullable=False),
        sa.Column("experiment_id", sa.String(64), nullable=False),
        sa.Column("status", replay_status, nullable=False),
        sa.Column("source_start", sa.DateTime(timezone=True)),
        sa.Column("source_end", sa.DateTime(timezone=True)),
        sa.Column("configuration", jsonb, nullable=False),
        sa.Column("processed_event_count", sa.Integer(), nullable=False),
        sa.Column("failed_event_count", sa.Integer(), nullable=False),
        sa.Column("request_count", sa.Integer(), nullable=False),
        sa.Column("last_event_id", sa.String(128)),
        sa.Column("last_event_timestamp", sa.DateTime(timezone=True)),
        sa.Column("checkpoint", jsonb, nullable=False),
        sa.Column("error_message", sa.Text()),
        sa.Column("artifact_path", sa.Text()),
        sa.Column("artifact_checksum", sa.String(64)),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(["dataset_version_id"], ["dataset_versions.dataset_version_id"]),
        sa.ForeignKeyConstraint(["experiment_id"], ["experiments.experiment_id"]),
    )
    op.create_index("ix_replay_runs_dataset_version_id", "replay_runs", ["dataset_version_id"])
    op.create_index("ix_replay_runs_experiment_id", "replay_runs", ["experiment_id"])


def downgrade() -> None:
    for table in (
        "replay_runs",
        "experiment_analyses",
        "attribution_results",
        "event_ingestion_rejections",
        "online_events",
        "promotion_decisions",
        "recommendation_impressions",
        "recommendation_requests",
        "experiment_assignments",
        "experiment_variants",
        "experiments",
    ):
        op.drop_table(table)
    postgresql.ENUM(name="replay_status").drop(op.get_bind(), checkfirst=True)
    postgresql.ENUM(name="experiment_status").drop(op.get_bind(), checkfirst=True)

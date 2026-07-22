"""Add versioned dataset ingestion tables.

Revision ID: 20260721_0002
Revises: 20260721_0001
Create Date: 2026-07-21 00:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20260721_0002"
down_revision: str | None = "20260721_0001"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None

event_type = postgresql.ENUM(
    "view",
    "click",
    "add_to_cart",
    "remove_from_cart",
    "purchase",
    "rating",
    name="interaction_event_type",
    create_type=False,
)
ingestion_status = postgresql.ENUM(
    "pending",
    "running",
    "completed",
    "failed",
    "completed_with_rejections",
    name="ingestion_status",
    create_type=False,
)
split_name = postgresql.ENUM("train", "validation", "test", name="split_name", create_type=False)


def upgrade() -> None:
    """Create canonical data, run-tracking, quality, and split tables."""
    event_type.create(op.get_bind(), checkfirst=True)
    ingestion_status.create(op.get_bind(), checkfirst=True)
    split_name.create(op.get_bind(), checkfirst=True)
    op.create_table(
        "users",
        sa.Column("user_id", sa.String(255), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True)),
        sa.Column("first_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("total_interactions", sa.Integer(), nullable=False),
        sa.Column("metadata", postgresql.JSONB(), nullable=False),
        sa.CheckConstraint("total_interactions >= 0", name="ck_users_total_interactions"),
    )
    op.create_table(
        "items",
        sa.Column("item_id", sa.String(255), primary_key=True),
        sa.Column("name", sa.String(500)),
        sa.Column("category_id", sa.String(255)),
        sa.Column("brand", sa.String(255)),
        sa.Column("price", sa.Numeric(14, 2)),
        sa.Column("active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True)),
        sa.Column("metadata", postgresql.JSONB(), nullable=False),
        sa.CheckConstraint("price IS NULL OR price >= 0", name="ck_items_price_nonnegative"),
    )
    op.create_index("ix_items_category_id", "items", ["category_id"])
    op.create_table(
        "dataset_versions",
        sa.Column("dataset_version_id", sa.String(64), primary_key=True),
        sa.Column("dataset_name", sa.String(255), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("source_version", sa.String(255)),
        sa.Column("raw_checksum", sa.String(64), nullable=False),
        sa.Column("manifest_checksum", sa.String(64), nullable=False),
        sa.Column("minimum_event_timestamp", sa.DateTime(timezone=True)),
        sa.Column("maximum_event_timestamp", sa.DateTime(timezone=True)),
        sa.Column("user_count", sa.Integer(), nullable=False),
        sa.Column("item_count", sa.Integer(), nullable=False),
        sa.Column("interaction_count", sa.Integer(), nullable=False),
        sa.Column("event_type_counts", postgresql.JSONB(), nullable=False),
        sa.Column("configuration", postgresql.JSONB(), nullable=False),
        sa.Column("schema_version", sa.String(64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_table(
        "interactions",
        sa.Column("event_id", sa.String(64), primary_key=True),
        sa.Column(
            "dataset_version_id",
            sa.String(64),
            sa.ForeignKey("dataset_versions.dataset_version_id"),
            nullable=False,
        ),
        sa.Column("user_id", sa.String(255), sa.ForeignKey("users.user_id"), nullable=False),
        sa.Column("item_id", sa.String(255), sa.ForeignKey("items.item_id")),
        sa.Column("event_type", event_type, nullable=False),
        sa.Column("event_timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("session_id", sa.String(255)),
        sa.Column("source", sa.String(255), nullable=False),
        sa.Column("recommendation_request_id", sa.String(255)),
        sa.Column("experiment_id", sa.String(255)),
        sa.Column("variant", sa.String(255)),
        sa.Column("promotion_id", sa.String(255)),
        sa.Column("metadata", postgresql.JSONB(), nullable=False),
        sa.Column(
            "ingested_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    for name, columns in (
        ("ix_interactions_user_id", ["user_id"]),
        ("ix_interactions_dataset_version_id", ["dataset_version_id"]),
        ("ix_interactions_item_id", ["item_id"]),
        ("ix_interactions_event_timestamp", ["event_timestamp"]),
        ("ix_interactions_event_type", ["event_type"]),
        ("ix_interactions_user_timestamp", ["user_id", "event_timestamp"]),
        ("ix_interactions_item_timestamp", ["item_id", "event_timestamp"]),
    ):
        op.create_index(name, "interactions", columns)
    op.create_table(
        "ingestion_runs",
        sa.Column("ingestion_run_id", sa.String(36), primary_key=True),
        sa.Column(
            "dataset_version_id",
            sa.String(64),
            sa.ForeignKey("dataset_versions.dataset_version_id"),
        ),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("status", ingestion_status, nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("rows_read", sa.Integer(), nullable=False),
        sa.Column("rows_accepted", sa.Integer(), nullable=False),
        sa.Column("rows_rejected", sa.Integer(), nullable=False),
        sa.Column("duplicate_count", sa.Integer(), nullable=False),
        sa.Column("runtime_ms", sa.Integer()),
        sa.Column("error_message", sa.Text()),
        sa.Column("configuration", postgresql.JSONB(), nullable=False),
    )
    op.create_table(
        "data_quality_results",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "dataset_version_id",
            sa.String(64),
            sa.ForeignKey("dataset_versions.dataset_version_id"),
            nullable=False,
        ),
        sa.Column("check_name", sa.String(255), nullable=False),
        sa.Column("passed", sa.Boolean(), nullable=False),
        sa.Column("affected_row_count", sa.Integer(), nullable=False),
        sa.Column("details", postgresql.JSONB(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_data_quality_results_dataset_version_id", "data_quality_results", ["dataset_version_id"]
    )
    op.create_table(
        "split_assignments",
        sa.Column(
            "event_id", sa.String(64), sa.ForeignKey("interactions.event_id"), primary_key=True
        ),
        sa.Column(
            "dataset_version_id",
            sa.String(64),
            sa.ForeignKey("dataset_versions.dataset_version_id"),
            primary_key=True,
        ),
        sa.Column("split_name", split_name, nullable=False),
        sa.Column(
            "assigned_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("split_configuration", postgresql.JSONB(), nullable=False),
    )


def downgrade() -> None:
    """Remove the Milestone 2 data pipeline schema."""
    op.drop_table("split_assignments")
    op.drop_index("ix_data_quality_results_dataset_version_id", table_name="data_quality_results")
    op.drop_table("data_quality_results")
    op.drop_table("ingestion_runs")
    for name in (
        "ix_interactions_item_timestamp",
        "ix_interactions_user_timestamp",
        "ix_interactions_event_type",
        "ix_interactions_event_timestamp",
        "ix_interactions_item_id",
        "ix_interactions_dataset_version_id",
        "ix_interactions_user_id",
    ):
        op.drop_index(name, table_name="interactions")
    op.drop_table("interactions")
    op.drop_table("dataset_versions")
    op.drop_index("ix_items_category_id", table_name="items")
    op.drop_table("items")
    op.drop_table("users")
    split_name.drop(op.get_bind(), checkfirst=True)
    ingestion_status.drop(op.get_bind(), checkfirst=True)
    event_type.drop(op.get_bind(), checkfirst=True)

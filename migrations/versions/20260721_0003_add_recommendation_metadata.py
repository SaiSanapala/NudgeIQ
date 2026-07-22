"""Add offline recommendation model and evaluation metadata.

Revision ID: 20260721_0003
Revises: 20260721_0002
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20260721_0003"
down_revision: str | None = "20260721_0002"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None

training_status = postgresql.ENUM(
    "running", "completed", "failed", name="training_status", create_type=False
)


def upgrade() -> None:
    """Create model-version and aggregate evaluation tables."""
    training_status.create(op.get_bind(), checkfirst=True)
    op.create_table(
        "model_versions",
        sa.Column("model_version_id", sa.String(64), primary_key=True),
        sa.Column("model_name", sa.String(128), nullable=False),
        sa.Column("model_type", sa.String(128), nullable=False),
        sa.Column("algorithm", sa.String(128), nullable=False),
        sa.Column(
            "dataset_version_id",
            sa.String(64),
            sa.ForeignKey("dataset_versions.dataset_version_id"),
            nullable=False,
        ),
        sa.Column("split_configuration", postgresql.JSONB(), nullable=False),
        sa.Column("artifact_path", sa.Text(), nullable=False),
        sa.Column("artifact_checksum", sa.String(64), nullable=False),
        sa.Column("configuration", postgresql.JSONB(), nullable=False),
        sa.Column("training_started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("training_completed_at", sa.DateTime(timezone=True)),
        sa.Column("training_status", training_status, nullable=False),
        sa.Column("training_event_count", sa.Integer(), nullable=False),
        sa.Column("training_user_count", sa.Integer(), nullable=False),
        sa.Column("training_item_count", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index("ix_model_versions_model_name", "model_versions", ["model_name"])
    op.create_index(
        "ix_model_versions_dataset_version_id", "model_versions", ["dataset_version_id"]
    )
    op.create_table(
        "evaluation_results",
        sa.Column("evaluation_id", sa.String(36), primary_key=True),
        sa.Column(
            "model_version_id",
            sa.String(64),
            sa.ForeignKey("model_versions.model_version_id"),
            nullable=False,
        ),
        sa.Column(
            "dataset_version_id",
            sa.String(64),
            sa.ForeignKey("dataset_versions.dataset_version_id"),
            nullable=False,
        ),
        sa.Column("evaluated_split", sa.String(32), nullable=False),
        sa.Column("metric_name", sa.String(128), nullable=False),
        sa.Column("metric_k", sa.Integer()),
        sa.Column("metric_value", sa.Numeric(18, 8), nullable=False),
        sa.Column("user_segment", sa.String(128), nullable=False),
        sa.Column("sample_size", sa.Integer(), nullable=False),
        sa.Column("evaluation_configuration", postgresql.JSONB(), nullable=False),
        sa.Column(
            "evaluated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_evaluation_results_model_version_id", "evaluation_results", ["model_version_id"]
    )
    op.create_index(
        "ix_evaluation_results_dataset_version_id", "evaluation_results", ["dataset_version_id"]
    )


def downgrade() -> None:
    """Remove offline model metadata tables."""
    op.drop_index("ix_evaluation_results_dataset_version_id", table_name="evaluation_results")
    op.drop_index("ix_evaluation_results_model_version_id", table_name="evaluation_results")
    op.drop_table("evaluation_results")
    op.drop_index("ix_model_versions_dataset_version_id", table_name="model_versions")
    op.drop_index("ix_model_versions_model_name", table_name="model_versions")
    op.drop_table("model_versions")
    training_status.drop(op.get_bind(), checkfirst=True)

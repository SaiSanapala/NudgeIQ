"""Add compact tuning and retrieval-ablation run registry.

Revision ID: 20260721_0006
Revises: 20260721_0005
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "20260721_0006"
down_revision = "20260721_0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "analysis_runs",
        sa.Column("run_id", sa.String(length=64), primary_key=True),
        sa.Column("run_type", sa.String(length=32), nullable=False),
        sa.Column("dataset_version_id", sa.String(length=64), nullable=False),
        sa.Column("evaluated_split", sa.String(length=32), nullable=False),
        sa.Column(
            "status", postgresql.ENUM(name="training_status", create_type=False), nullable=False
        ),
        sa.Column("configuration", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("summary", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("artifact_path", sa.Text(), nullable=True),
        sa.Column("artifact_checksum", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["dataset_version_id"], ["dataset_versions.dataset_version_id"]),
    )
    op.create_index("ix_analysis_runs_run_type", "analysis_runs", ["run_type"])
    op.create_index("ix_analysis_runs_dataset_version_id", "analysis_runs", ["dataset_version_id"])


def downgrade() -> None:
    op.drop_index("ix_analysis_runs_dataset_version_id", table_name="analysis_runs")
    op.drop_index("ix_analysis_runs_run_type", table_name="analysis_runs")
    op.drop_table("analysis_runs")

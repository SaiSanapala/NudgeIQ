"""Add synthetic uplift dataset and targeting-policy registries.

Revision ID: 20260722_0008
Revises: 20260722_0007
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "20260722_0008"
down_revision = "20260722_0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "uplift_dataset_versions",
        sa.Column("uplift_dataset_version_id", sa.String(64), primary_key=True),
        sa.Column("dataset_version_id", sa.String(64), nullable=False),
        sa.Column("simulation_version", sa.String(64), nullable=False),
        sa.Column("feature_set_version", sa.String(64), nullable=False),
        sa.Column("artifact_path", sa.Text(), nullable=True),
        sa.Column("artifact_checksum", sa.String(64), nullable=True),
        sa.Column("hidden_artifact_checksum", sa.String(64), nullable=True),
        sa.Column("configuration", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("summary", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "status", postgresql.ENUM(name="training_status", create_type=False), nullable=False
        ),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(["dataset_version_id"], ["dataset_versions.dataset_version_id"]),
    )
    op.create_index(
        "ix_uplift_dataset_versions_dataset_version_id",
        "uplift_dataset_versions",
        ["dataset_version_id"],
    )
    op.create_table(
        "targeting_policy_versions",
        sa.Column("targeting_policy_version_id", sa.String(64), primary_key=True),
        sa.Column("model_version_id", sa.String(64), nullable=False),
        sa.Column("dataset_version_id", sa.String(64), nullable=False),
        sa.Column("artifact_path", sa.Text(), nullable=True),
        sa.Column("artifact_checksum", sa.String(64), nullable=True),
        sa.Column("configuration", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("summary", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "status", postgresql.ENUM(name="training_status", create_type=False), nullable=False
        ),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(["model_version_id"], ["model_versions.model_version_id"]),
        sa.ForeignKeyConstraint(["dataset_version_id"], ["dataset_versions.dataset_version_id"]),
    )
    op.create_index(
        "ix_targeting_policy_versions_model_version_id",
        "targeting_policy_versions",
        ["model_version_id"],
    )
    op.create_index(
        "ix_targeting_policy_versions_dataset_version_id",
        "targeting_policy_versions",
        ["dataset_version_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_targeting_policy_versions_dataset_version_id",
        table_name="targeting_policy_versions",
    )
    op.drop_index(
        "ix_targeting_policy_versions_model_version_id",
        table_name="targeting_policy_versions",
    )
    op.drop_table("targeting_policy_versions")
    op.drop_index(
        "ix_uplift_dataset_versions_dataset_version_id",
        table_name="uplift_dataset_versions",
    )
    op.drop_table("uplift_dataset_versions")

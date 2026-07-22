"""Add compact ranking-dataset artifact registry.

Revision ID: 20260722_0007
Revises: 20260721_0006
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "20260722_0007"
down_revision = "20260721_0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "ranking_dataset_versions",
        sa.Column("ranking_dataset_version_id", sa.String(length=64), primary_key=True),
        sa.Column("dataset_version_id", sa.String(length=64), nullable=False),
        sa.Column("retrieval_configuration_id", sa.String(length=64), nullable=False),
        sa.Column("feature_set_version", sa.String(length=64), nullable=False),
        sa.Column("artifact_path", sa.Text(), nullable=True),
        sa.Column("artifact_checksum", sa.String(length=64), nullable=True),
        sa.Column("configuration", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("summary", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "status", postgresql.ENUM(name="training_status", create_type=False), nullable=False
        ),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["dataset_version_id"], ["dataset_versions.dataset_version_id"]),
        sa.ForeignKeyConstraint(
            ["retrieval_configuration_id"],
            ["retrieval_configurations.retrieval_configuration_id"],
        ),
    )
    op.create_index(
        "ix_ranking_dataset_versions_dataset_version_id",
        "ranking_dataset_versions",
        ["dataset_version_id"],
    )
    op.create_index(
        "ix_ranking_dataset_versions_retrieval_configuration_id",
        "ranking_dataset_versions",
        ["retrieval_configuration_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_ranking_dataset_versions_retrieval_configuration_id",
        table_name="ranking_dataset_versions",
    )
    op.drop_index(
        "ix_ranking_dataset_versions_dataset_version_id",
        table_name="ranking_dataset_versions",
    )
    op.drop_table("ranking_dataset_versions")

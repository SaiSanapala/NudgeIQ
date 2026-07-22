"""Add versioned metadata for unified candidate retrieval.

Revision ID: 20260721_0005
Revises: 20260721_0004
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "20260721_0005"
down_revision = "20260721_0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "retrieval_configurations",
        sa.Column("retrieval_configuration_id", sa.String(length=64), primary_key=True),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("dataset_version_id", sa.String(length=64), nullable=False),
        sa.Column("split_configuration", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("source_model_versions", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("configuration", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("artifact_path", sa.Text(), nullable=True),
        sa.Column("artifact_checksum", sa.String(length=64), nullable=True),
        sa.Column(
            "status",
            postgresql.ENUM(name="training_status", create_type=False),
            nullable=False,
        ),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["dataset_version_id"], ["dataset_versions.dataset_version_id"]),
    )
    op.create_index(
        "ix_retrieval_configurations_dataset_version_id",
        "retrieval_configurations",
        ["dataset_version_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_retrieval_configurations_dataset_version_id", table_name="retrieval_configurations"
    )
    op.drop_table("retrieval_configurations")

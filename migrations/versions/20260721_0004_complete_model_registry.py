"""Complete model registry lifecycle fields.

Revision ID: 20260721_0004
Revises: 20260721_0003
"""

import sqlalchemy as sa
from alembic import op

revision = "20260721_0004"
down_revision = "20260721_0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "model_versions",
        sa.Column("schema_version", sa.String(length=64), server_default="v1", nullable=False),
    )
    op.add_column("model_versions", sa.Column("code_version", sa.String(length=128), nullable=True))
    op.add_column("model_versions", sa.Column("error_message", sa.Text(), nullable=True))
    op.alter_column("model_versions", "artifact_path", existing_type=sa.Text(), nullable=True)
    op.alter_column(
        "model_versions", "artifact_checksum", existing_type=sa.String(length=64), nullable=True
    )
    op.execute("ALTER TYPE training_status ADD VALUE IF NOT EXISTS 'pending'")


def downgrade() -> None:
    op.execute(
        "UPDATE model_versions SET training_status = 'failed' WHERE training_status = 'pending'"
    )
    op.execute("UPDATE model_versions SET artifact_path = '' WHERE artifact_path IS NULL")
    op.execute("UPDATE model_versions SET artifact_checksum = '' WHERE artifact_checksum IS NULL")
    op.alter_column(
        "model_versions", "artifact_checksum", existing_type=sa.String(length=64), nullable=False
    )
    op.alter_column("model_versions", "artifact_path", existing_type=sa.Text(), nullable=False)
    op.drop_column("model_versions", "error_message")
    op.drop_column("model_versions", "code_version")
    op.drop_column("model_versions", "schema_version")
    op.execute(
        "ALTER TABLE model_versions ALTER COLUMN training_status "
        "TYPE varchar USING training_status::text"
    )
    op.execute("DROP TYPE training_status")
    op.execute("CREATE TYPE training_status AS ENUM ('running', 'completed', 'failed')")
    op.execute(
        "ALTER TABLE model_versions ALTER COLUMN training_status TYPE training_status "
        "USING training_status::training_status"
    )

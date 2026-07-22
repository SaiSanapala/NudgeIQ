"""Close Milestone 8 operational audit gaps.

Revision ID: 20260722_0012
Revises: 20260722_0011
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20260722_0012"
down_revision: str | None = "20260722_0011"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("alerts", sa.Column("suppressed_at", sa.DateTime(timezone=True)))
    op.add_column("alerts", sa.Column("suppressed_by", sa.String(128)))
    op.add_column("alerts", sa.Column("suppression_reason", sa.Text()))
    op.add_column("alerts", sa.Column("suppression_expires_at", sa.DateTime(timezone=True)))
    op.add_column("drift_reference_profiles", sa.Column("rejected_at", sa.DateTime(timezone=True)))
    op.add_column("drift_reference_profiles", sa.Column("rejected_by", sa.String(128)))
    op.add_column("drift_reference_profiles", sa.Column("rejection_reason", sa.Text()))
    jsonb = postgresql.JSONB(astext_type=sa.Text())
    op.create_table(
        "feature_snapshots",
        sa.Column("feature_snapshot_id", sa.String(64), primary_key=True),
        sa.Column("recommendation_request_id", sa.String(64), nullable=False),
        sa.Column("model_version_id", sa.String(64), nullable=False),
        sa.Column("feature_set_version", sa.String(64), nullable=False),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("feature_order", jsonb, nullable=False),
        sa.Column("features", jsonb, nullable=False),
        sa.Column("captured_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "recommendation_request_id",
            "model_version_id",
            name="uq_feature_snapshot_request_model",
        ),
    )
    for column in (
        "recommendation_request_id",
        "model_version_id",
        "feature_set_version",
        "captured_at",
        "expires_at",
    ):
        op.create_index(f"ix_feature_snapshots_{column}", "feature_snapshots", [column])


def downgrade() -> None:
    op.drop_table("feature_snapshots")
    for column in ("rejection_reason", "rejected_by", "rejected_at"):
        op.drop_column("drift_reference_profiles", column)
    for column in (
        "suppression_expires_at",
        "suppression_reason",
        "suppressed_by",
        "suppressed_at",
    ):
        op.drop_column("alerts", column)

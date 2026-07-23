"""Persist exact model inputs and bounded candidate evidence.

Revision ID: 20260723_0013
Revises: 20260722_0012
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20260723_0013"
down_revision: str | None = "20260722_0012"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    jsonb = postgresql.JSONB(astext_type=sa.Text())
    op.drop_constraint("uq_feature_snapshot_request_model", "feature_snapshots", type_="unique")
    op.add_column(
        "feature_snapshots",
        sa.Column("entity_id", sa.String(128), nullable=False, server_default="request"),
    )
    op.add_column(
        "feature_snapshots",
        sa.Column(
            "feature_registry_version",
            sa.String(64),
            nullable=False,
            server_default="unknown",
        ),
    )
    op.add_column(
        "feature_snapshots",
        sa.Column("feature_types", jsonb, nullable=False, server_default=sa.text("'{}'::jsonb")),
    )
    op.add_column(
        "feature_snapshots",
        sa.Column(
            "missing_indicators", jsonb, nullable=False, server_default=sa.text("'{}'::jsonb")
        ),
    )
    op.add_column(
        "feature_snapshots",
        sa.Column(
            "default_indicators", jsonb, nullable=False, server_default=sa.text("'{}'::jsonb")
        ),
    )
    op.add_column(
        "feature_snapshots",
        sa.Column(
            "prediction_timestamp",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.add_column(
        "feature_snapshots",
        sa.Column(
            "schema_version",
            sa.String(64),
            nullable=False,
            server_default="feature-snapshot-v2",
        ),
    )
    op.add_column(
        "feature_snapshots",
        sa.Column("snapshot_checksum", sa.String(64), nullable=False, server_default=""),
    )
    op.create_unique_constraint(
        "uq_feature_snapshot_request_model_entity",
        "feature_snapshots",
        ["recommendation_request_id", "model_version_id", "entity_id"],
    )
    op.create_index(
        "ix_feature_snapshots_prediction_timestamp",
        "feature_snapshots",
        ["prediction_timestamp"],
    )

    op.create_table(
        "recommendation_candidates",
        sa.Column("recommendation_candidate_id", sa.String(64), primary_key=True),
        sa.Column(
            "recommendation_request_id",
            sa.String(64),
            sa.ForeignKey("recommendation_requests.recommendation_request_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("user_id", sa.String(255), nullable=False),
        sa.Column("item_id", sa.String(255), nullable=False),
        sa.Column("candidate_rank", sa.Integer(), nullable=False),
        sa.Column("retrieval_sources", jsonb, nullable=False),
        sa.Column("source_ranks", jsonb, nullable=False),
        sa.Column("source_scores", jsonb, nullable=False),
        sa.Column("source_model_versions", jsonb, nullable=False),
        sa.Column("retrieval_configuration_id", sa.String(64), nullable=False),
        sa.Column("eligible", sa.Boolean(), nullable=False),
        sa.Column("popularity_profile_version", sa.String(128), nullable=False),
        sa.Column("popularity_band", sa.String(32), nullable=False),
        sa.Column("generated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "recommendation_request_id",
            "item_id",
            name="uq_recommendation_candidate_request_item",
        ),
    )
    for column in (
        "recommendation_request_id",
        "user_id",
        "item_id",
        "retrieval_configuration_id",
        "popularity_band",
        "expires_at",
    ):
        op.create_index(
            f"ix_recommendation_candidates_{column}",
            "recommendation_candidates",
            [column],
        )


def downgrade() -> None:
    op.drop_table("recommendation_candidates")
    op.drop_index("ix_feature_snapshots_prediction_timestamp", table_name="feature_snapshots")
    op.drop_constraint(
        "uq_feature_snapshot_request_model_entity",
        "feature_snapshots",
        type_="unique",
    )
    # Milestone 8 v1 allowed one generic snapshot per request/model. Keep the
    # deterministic lowest identifier when rolling back from per-candidate
    # snapshots so the former uniqueness constraint can be restored.
    op.execute(
        """
        DELETE FROM feature_snapshots AS snapshot
        USING (
            SELECT feature_snapshot_id
            FROM (
                SELECT feature_snapshot_id,
                       row_number() OVER (
                           PARTITION BY recommendation_request_id, model_version_id
                           ORDER BY feature_snapshot_id
                       ) AS position
                FROM feature_snapshots
            ) AS ranked
            WHERE position > 1
        ) AS duplicate
        WHERE snapshot.feature_snapshot_id = duplicate.feature_snapshot_id
        """
    )
    for column in (
        "snapshot_checksum",
        "schema_version",
        "prediction_timestamp",
        "default_indicators",
        "missing_indicators",
        "feature_types",
        "feature_registry_version",
        "entity_id",
    ):
        op.drop_column("feature_snapshots", column)
    op.create_unique_constraint(
        "uq_feature_snapshot_request_model",
        "feature_snapshots",
        ["recommendation_request_id", "model_version_id"],
    )

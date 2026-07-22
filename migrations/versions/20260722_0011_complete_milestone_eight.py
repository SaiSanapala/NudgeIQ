"""Add shadow deployments and drift reference profiles.

Revision ID: 20260722_0011
Revises: 20260722_0010
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20260722_0011"
down_revision: str | None = "20260722_0010"
branch_labels: Sequence[str] | None = None
depends_on: Sequence[str] | None = None


def upgrade() -> None:
    jsonb = postgresql.JSONB(astext_type=sa.Text())
    op.create_table(
        "shadow_deployments",
        sa.Column("shadow_deployment_id", sa.String(64), primary_key=True),
        sa.Column("model_family", sa.String(64), nullable=False),
        sa.Column("active_model_version_id", sa.String(64), nullable=False),
        sa.Column("shadow_model_version_id", sa.String(64), nullable=False),
        sa.Column("active_retrieval_configuration_id", sa.String(64), nullable=False),
        sa.Column("shadow_retrieval_configuration_id", sa.String(64), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("traffic_basis_points", sa.Integer(), nullable=False),
        sa.Column("eligibility_configuration", jsonb, nullable=False),
        sa.Column("start_at", sa.DateTime(timezone=True)),
        sa.Column("end_at", sa.DateTime(timezone=True)),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("configuration", jsonb, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.CheckConstraint(
            "traffic_basis_points >= 0 AND traffic_basis_points <= 10000",
            name="ck_shadow_deployments_traffic_basis_points",
        ),
    )
    op.create_index("ix_shadow_deployments_model_family", "shadow_deployments", ["model_family"])
    op.create_index("ix_shadow_deployments_status", "shadow_deployments", ["status"])
    op.create_table(
        "drift_reference_profiles",
        sa.Column("reference_profile_id", sa.String(64), primary_key=True),
        sa.Column("model_version_id", sa.String(64), nullable=False),
        sa.Column("feature_set_version", sa.String(64), nullable=False),
        sa.Column("dataset_version_id", sa.String(64), nullable=False),
        sa.Column("source_split", sa.String(32), nullable=False),
        sa.Column("reference_window_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reference_window_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("extraction_configuration", jsonb, nullable=False),
        sa.Column("comparison", jsonb, nullable=False),
        sa.Column("sample_size", sa.Integer(), nullable=False),
        sa.Column("artifact_path", sa.Text(), nullable=False),
        sa.Column("artifact_checksum", sa.String(64), nullable=False),
        sa.Column("schema_version", sa.String(64), nullable=False),
        sa.Column("code_version", sa.String(128)),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("approved_at", sa.DateTime(timezone=True)),
        sa.Column("approved_by", sa.String(128)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(["model_version_id"], ["model_versions.model_version_id"]),
        sa.ForeignKeyConstraint(["dataset_version_id"], ["dataset_versions.dataset_version_id"]),
    )
    op.create_index(
        "ix_drift_reference_profiles_model_version_id",
        "drift_reference_profiles",
        ["model_version_id"],
    )
    op.create_index(
        "ix_drift_reference_profiles_dataset_version_id",
        "drift_reference_profiles",
        ["dataset_version_id"],
    )
    op.create_index("ix_drift_reference_profiles_status", "drift_reference_profiles", ["status"])
    op.add_column("shadow_runs", sa.Column("shadow_deployment_id", sa.String(64)))
    op.add_column("shadow_runs", sa.Column("active_retrieval_configuration_id", sa.String(64)))
    op.add_column("shadow_runs", sa.Column("shadow_retrieval_configuration_id", sa.String(64)))
    op.add_column("shadow_runs", sa.Column("active_ranking_model_version_id", sa.String(64)))
    op.add_column("shadow_runs", sa.Column("shadow_ranking_model_version_id", sa.String(64)))
    op.add_column(
        "shadow_runs",
        sa.Column("shown_to_user", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.create_foreign_key(
        "fk_shadow_runs_deployment",
        "shadow_runs",
        "shadow_deployments",
        ["shadow_deployment_id"],
        ["shadow_deployment_id"],
    )
    op.create_index("ix_shadow_runs_shadow_deployment_id", "shadow_runs", ["shadow_deployment_id"])


def downgrade() -> None:
    op.drop_index("ix_shadow_runs_shadow_deployment_id", table_name="shadow_runs")
    op.drop_constraint("fk_shadow_runs_deployment", "shadow_runs", type_="foreignkey")
    for column in (
        "shown_to_user",
        "shadow_ranking_model_version_id",
        "active_ranking_model_version_id",
        "shadow_retrieval_configuration_id",
        "active_retrieval_configuration_id",
        "shadow_deployment_id",
    ):
        op.drop_column("shadow_runs", column)
    op.drop_table("drift_reference_profiles")
    op.drop_table("shadow_deployments")

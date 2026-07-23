"""Report-first reconciliation of authoritative PostgreSQL and auxiliary MLflow state."""

from pathlib import Path
from typing import Any

from mlflow import MlflowClient
from sqlalchemy import delete, func, select, text

from nudgeiq.models.operations import DriftReferenceProfile, FeatureSnapshot
from nudgeiq.models.recommendation import EvaluationResult, ModelVersion, TrainingStatus
from nudgeiq.recommendation.artifacts import ArtifactError, load_model
from nudgeiq.repositories.recommendation import RecommendationRepository


def _test_scoped(path: str | None, namespace: str | None = None) -> bool:
    if not path:
        return False
    if namespace:
        return namespace in path
    return any(marker in path for marker in ("pytest-", "/tmp/", "/private/var/"))


async def reconcile_registry(
    models: RecommendationRepository,
    *,
    tracking_uri: str,
    registered_model: str,
    cleanup_test_records: bool = False,
    confirmed: bool = False,
    namespace: str | None = None,
) -> dict[str, Any]:
    if cleanup_test_records and not confirmed:
        raise ValueError("test-record cleanup requires explicit confirmation")
    rows = await models.list_models()
    before_count = len(rows)
    model_rows = {row.model_version_id: row for row in rows}
    postgresql: dict[str, dict[str, Any]] = {}
    for row in rows:
        status = "healthy"
        if _test_scoped(row.artifact_path, namespace):
            status = "expired_test_record"
        elif not row.artifact_path or not Path(row.artifact_path).exists():
            status = "missing_artifact"
        else:
            try:
                _, manifest = load_model(row.artifact_path)
                if manifest["manifest_checksum"] != row.artifact_checksum:
                    status = "checksum_mismatch"
            except (ArtifactError, OSError, ValueError):
                status = "checksum_mismatch"
        postgresql[row.model_version_id] = {
            "classification": status,
            "artifact_path": row.artifact_path,
        }
    client = MlflowClient(tracking_uri)
    versions = client.search_model_versions(f"name='{registered_model}'")
    mlflow_rows: list[dict[str, Any]] = []
    aliases: dict[str, str] = {}
    registered = client.get_registered_model(registered_model)
    aliases = dict(registered.aliases)
    protected_versions = set(aliases.values())
    protected_model_ids: set[str] = set()
    for version in versions:
        if not version.run_id:
            mlflow_rows.append(
                {
                    "registered_version": version.version,
                    "model_version_id": None,
                    "classification": "orphaned_mlflow",
                }
            )
            continue
        run = client.get_run(version.run_id)
        tags = dict(run.data.tags)
        identifier = tags.get("postgresql_model_version_id") or tags.get("nudgeiq_model_version")
        linked = postgresql.get(str(identifier)) if identifier else None
        if str(version.version) in protected_versions and identifier:
            protected_model_ids.add(str(identifier))
        classification = "healthy"
        if not linked:
            classification = "orphaned_mlflow"
        elif linked["classification"] != "healthy":
            classification = linked["classification"]
        required = {
            "dataset_version",
            "artifact_manifest_checksum",
            "code_version",
            "schema_version",
        }
        if classification == "healthy" and not required <= set(tags):
            classification = "incompatible_metadata"
        if str(version.version) in protected_versions and classification != "healthy":
            classification = "stale_alias"
        mlflow_rows.append(
            {
                "registered_version": version.version,
                "model_version_id": identifier,
                "classification": classification,
            }
        )
        if (
            cleanup_test_records
            and str(version.version) not in protected_versions
            and identifier
            and postgresql.get(identifier, {}).get("classification") == "expired_test_record"
        ):
            client.delete_model_version(registered_model, version.version)
    deleted_records = 0
    quarantined_records = 0
    if cleanup_test_records:
        if not hasattr(models, "session"):
            for identifier, payload in postgresql.items():
                if payload["classification"] == "expired_test_record":
                    row = model_rows[identifier]
                    row.training_status = TrainingStatus.FAILED
                    row.error_message = "expired integration-test artifact quarantined"
                    quarantined_records += 1
            await models.commit()
            after_count = before_count
        else:
            for identifier, payload in postgresql.items():
                if (
                    payload["classification"] != "expired_test_record"
                    or identifier in protected_model_ids
                ):
                    continue
                await models.session.execute(
                    delete(EvaluationResult).where(EvaluationResult.model_version_id == identifier)
                )
                await models.session.execute(
                    delete(FeatureSnapshot).where(FeatureSnapshot.model_version_id == identifier)
                )
                await models.session.execute(
                    delete(DriftReferenceProfile).where(
                        DriftReferenceProfile.model_version_id == identifier
                    )
                )
                dependencies = int(
                    await models.session.scalar(
                        text(
                            """
                            SELECT
                              (SELECT count(*) FROM targeting_policy_versions
                               WHERE model_version_id=:identifier)
                            + (SELECT count(*) FROM experiment_variants
                               WHERE ranking_model_version_id=:identifier
                                  OR uplift_model_version_id=:identifier)
                            + (SELECT count(*) FROM model_promotion_decisions
                               WHERE candidate_model_version_id=:identifier
                                  OR incumbent_model_version_id=:identifier)
                            + (SELECT count(*) FROM shadow_deployments
                               WHERE active_model_version_id=:identifier
                                  OR shadow_model_version_id=:identifier)
                            + (SELECT count(*) FROM shadow_runs
                               WHERE active_model_version_id=:identifier
                                  OR shadow_model_version_id=:identifier)
                            """
                        ),
                        {"identifier": identifier},
                    )
                    or 0
                )
                payload["dependent_rows"] = dependencies
                row = model_rows[identifier]
                if dependencies:
                    row.training_status = TrainingStatus.FAILED
                    row.error_message = (
                        "expired integration-test artifact retained because "
                        "audit dependencies exist"
                    )
                    quarantined_records += 1
                else:
                    await models.session.delete(row)
                    payload["classification"] = "deleted_expired_test_record"
                    deleted_records += 1
            await models.commit()
            after_count = int(
                await models.session.scalar(select(func.count()).select_from(ModelVersion)) or 0
            )
    else:
        after_count = before_count
    linked_ids = {str(item["model_version_id"]) for item in mlflow_rows if item["model_version_id"]}
    for identifier, payload in postgresql.items():
        if identifier not in linked_ids and payload["classification"] == "healthy":
            payload["classification"] = "orphaned_postgresql"
    return {
        "postgresql": postgresql,
        "mlflow": mlflow_rows,
        "aliases": aliases,
        "summary": {
            "postgresql_records": len(postgresql),
            "mlflow_versions": len(mlflow_rows),
            "healthy_postgresql": sum(
                v["classification"] == "healthy" for v in postgresql.values()
            ),
            "healthy_mlflow": sum(v["classification"] == "healthy" for v in mlflow_rows),
            "before_postgresql_records": before_count,
            "after_postgresql_records": after_count,
            "deleted_expired_test_records": deleted_records,
            "quarantined_expired_test_records": quarantined_records,
        },
        "cleanup_applied": cleanup_test_records,
    }

"""Audited promotion, rollback, pipeline, and shadow operations."""

import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

from sqlalchemy import text

from nudgeiq.models.operations import (
    Alert,
    AlertStatus,
    ModelPromotionDecision,
    MonitoringRun,
    PipelineRun,
    RunStatus,
    ShadowRun,
)
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.pipelines.mlflow_tracking import (
    registered_model_name,
    safe_track,
    validate_mlflow_alias,
)
from nudgeiq.pipelines.promotion import evaluate_promotion_gates
from nudgeiq.pipelines.shadow import compare_outputs
from nudgeiq.recommendation.artifacts import ArtifactError, load_model, sha256_file
from nudgeiq.repositories.recommendation import RecommendationRepository


def _identifier(prefix: str, payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return f"{prefix}-{sha256(encoded.encode()).hexdigest()[:20]}"


def _write_decision_artifact(
    path: Path, comparison: dict[str, Any], gates: list[dict[str, Any]]
) -> dict[str, Any]:
    if not path.exists():
        path.mkdir(parents=True)
        (path / "comparison.json").write_text(
            json.dumps(comparison, sort_keys=True, indent=2) + "\n"
        )
        (path / "gates.json").write_text(json.dumps(gates, sort_keys=True, indent=2) + "\n")
        (path / "report.md").write_text(
            "# Model promotion decision\n\nActivation requires explicit approval.\n"
        )
        files = {
            name: sha256_file(path / name)
            for name in ("comparison.json", "gates.json", "report.md")
        }
        (path / "manifest.json").write_text(
            json.dumps(
                {"artifact_schema_version": "promotion-decision-v1", "files": files},
                sort_keys=True,
                indent=2,
            )
            + "\n"
        )
    return {"manifest_checksum": sha256_file(path / "manifest.json")}


async def evaluate_model_promotion(
    operations: MonitoringRepository,
    models: RecommendationRepository,
    *,
    candidate_version: str,
    incumbent_version: str | None,
    model_type: str,
    candidate_metrics: dict[str, float],
    incumbent_metrics: dict[str, float],
    gate_configuration: dict[str, Any],
    artifact_root: Path,
    test_split_used: bool = False,
    hidden_truth_contaminated: bool = False,
) -> ModelPromotionDecision:
    candidate = await models.get_model(candidate_version)
    if not candidate or not candidate.artifact_path:
        raise ValueError("candidate model registry record and artifact are required")
    artifact_valid = True
    try:
        _, manifest = load_model(candidate.artifact_path)
        artifact_valid = manifest["manifest_checksum"] == candidate.artifact_checksum
    except ArtifactError:
        artifact_valid = False
    decision, gates = evaluate_promotion_gates(
        model_type,
        candidate_metrics,
        incumbent_metrics,
        gate_configuration,
        artifact_valid=artifact_valid,
        test_split_used=test_split_used,
        hidden_truth_contaminated=hidden_truth_contaminated,
    )
    gate_payload = [item.__dict__ for item in gates]
    identifier = _identifier(
        "promotion",
        {
            "candidate": candidate_version,
            "incumbent": incumbent_version,
            "type": model_type,
            "metrics": candidate_metrics,
            "gates": gate_configuration,
        },
    )
    existing = await operations.get_promotion(identifier)
    if existing:
        return existing
    path = artifact_root / identifier
    manifest = _write_decision_artifact(
        path, {"candidate": candidate_metrics, "incumbent": incumbent_metrics}, gate_payload
    )
    record = ModelPromotionDecision(
        promotion_decision_id=identifier,
        candidate_model_version_id=candidate_version,
        incumbent_model_version_id=incumbent_version,
        model_type=model_type,
        decision=decision,
        decision_reason="all gates passed; explicit approval required"
        if decision == "promote"
        else "one or more gates failed or lacked evidence",
        gates={"results": gate_payload, "configuration": gate_configuration},
        comparison_metrics={
            "candidate": candidate_metrics,
            "incumbent": incumbent_metrics,
            "test_split_used": test_split_used,
        },
        artifact_path=str(path),
        artifact_checksum=manifest["manifest_checksum"],
    )
    await operations.add_promotion(record)
    await operations.commit()
    return record


async def approve_promotion(
    operations: MonitoringRepository,
    models: RecommendationRepository,
    identifier: str,
    *,
    approved_by: str,
    mlflow_tracking_uri: str,
) -> ModelPromotionDecision:
    record = await operations.get_promotion(identifier)
    if not record:
        raise LookupError("promotion decision not found")
    if record.decision != "promote" or record.approved_at is not None:
        raise ValueError("only an unapproved promote recommendation can be approved")
    model = await models.get_model(record.candidate_model_version_id)
    if not model or not model.artifact_path:
        raise ValueError("candidate artifact is unavailable")
    _, manifest = load_model(model.artifact_path)
    if manifest["manifest_checksum"] != model.artifact_checksum:
        raise ArtifactError("candidate registry checksum mismatch")
    tracking = safe_track(
        tracking_uri=mlflow_tracking_uri,
        experiment_name="nudgeiq-model-promotions",
        model_version_id=model.model_version_id,
        model_family=record.model_type,
        artifact_path=Path(model.artifact_path),
        parameters=model.configuration,
        metrics={
            key: float(value) for key, value in record.comparison_metrics["candidate"].items()
        },
        tags={"promotion_decision_id": identifier, "approval": "manual"},
        linkage={
            "dataset_version": model.dataset_version_id,
            "artifact_checksum": model.artifact_checksum,
            "schema_version": model.schema_version,
            "code_version": model.code_version or "unknown",
            "feature_version": model.configuration.get("feature_set_version", "unavailable"),
            "retrieval_configuration": model.configuration.get(
                "retrieval_configuration_id", "unavailable"
            ),
            "training_split": "train",
            "validation_definition": record.comparison_metrics.get(
                "validation_definition", "persisted validation assignments"
            ),
            "data_source_label": "synthetic"
            if "synthetic" in model.dataset_version_id
            else "real_source",
        },
        register=True,
        alias="champion",
    )
    if tracking.get("status") != "tracked":
        raise RuntimeError("promotion alias activation failed")
    linkage = await validate_mlflow_alias(
        models,
        tracking_uri=mlflow_tracking_uri,
        registered_model=registered_model_name(record.model_type),
        alias="champion",
        expected_family=record.model_type,
        expected_dataset_version=model.dataset_version_id,
    )
    record.approved_at, record.approved_by = datetime.now(UTC), approved_by
    record.comparison_metrics = {
        **record.comparison_metrics,
        "mlflow": tracking,
        "alias_validation": linkage,
    }
    await operations.commit()
    return record


async def reject_promotion(
    operations: MonitoringRepository, identifier: str, *, approved_by: str
) -> ModelPromotionDecision:
    record = await operations.get_promotion(identifier)
    if not record:
        raise LookupError("promotion decision not found")
    if record.approved_at:
        raise ValueError("an approved promotion cannot be rejected; create a rollback")
    record.decision, record.decision_reason = "reject", f"manually rejected by {approved_by}"
    await operations.commit()
    return record


async def rollback_promotion(
    operations: MonitoringRepository,
    models: RecommendationRepository,
    identifier: str,
    *,
    approved_by: str,
    mlflow_tracking_uri: str,
) -> ModelPromotionDecision:
    failed = await operations.get_promotion(identifier)
    if not failed or not failed.approved_at or not failed.incumbent_model_version_id:
        raise ValueError("rollback requires an approved decision with an incumbent")
    incumbent = await models.get_model(failed.incumbent_model_version_id)
    if not incumbent or not incumbent.artifact_path:
        raise ValueError("previous incumbent artifact is unavailable")
    rollback_id = _identifier("rollback", [identifier, incumbent.model_version_id])
    existing = await operations.get_promotion(rollback_id)
    if existing:
        return existing
    try:
        recommender: Any
        recommender, manifest = load_model(incumbent.artifact_path)
        if manifest["manifest_checksum"] != incumbent.artifact_checksum:
            raise ArtifactError("rollback artifact checksum mismatch")
        smoke = recommender.recommend("__rollback_readiness_smoke__", 1)
        await operations.session.execute(text("SELECT 1"))
        tracking = safe_track(
            tracking_uri=mlflow_tracking_uri,
            experiment_name="nudgeiq-model-rollbacks",
            model_version_id=incumbent.model_version_id,
            model_family=failed.model_type,
            artifact_path=Path(incumbent.artifact_path),
            parameters=incumbent.configuration,
            metrics={},
            tags={"rollback_of": identifier, "approval": "manual"},
            linkage={
                "dataset_version": incumbent.dataset_version_id,
                "artifact_checksum": incumbent.artifact_checksum,
                "schema_version": incumbent.schema_version,
                "code_version": incumbent.code_version or "unknown",
                "feature_version": incumbent.configuration.get(
                    "feature_set_version", "unavailable"
                ),
                "retrieval_configuration": incumbent.configuration.get(
                    "retrieval_configuration_id", "unavailable"
                ),
                "training_split": "train",
                "validation_definition": "rollback to previously approved model",
                "data_source_label": (
                    "synthetic" if "synthetic" in incumbent.dataset_version_id else "real_source"
                ),
            },
            register=True,
            alias="champion",
        )
        if tracking.get("status") != "tracked":
            raise RuntimeError("rollback alias activation failed")
        linkage = await validate_mlflow_alias(
            models,
            tracking_uri=mlflow_tracking_uri,
            registered_model=registered_model_name(failed.model_type),
            alias="champion",
            expected_family=failed.model_type,
            expected_dataset_version=incumbent.dataset_version_id,
        )
    except Exception as error:
        now = datetime.now(UTC)
        failed_rollback = ModelPromotionDecision(
            promotion_decision_id=rollback_id,
            candidate_model_version_id=incumbent.model_version_id,
            incumbent_model_version_id=failed.candidate_model_version_id,
            model_type=failed.model_type,
            decision="reject",
            decision_reason=f"rollback readiness verification failed: {error}",
            gates={"rollback_artifact_valid": False, "readiness_verified": False},
            comparison_metrics={
                "rollback_of": identifier,
                "readiness_verification": {"status": "failed", "error": str(error)[:1000]},
            },
            approved_by=approved_by,
        )
        run_id = _identifier("rollback-readiness", rollback_id)
        run = MonitoringRun(
            monitoring_run_id=run_id,
            monitoring_type="rollback_readiness",
            model_version_id=incumbent.model_version_id,
            current_window_start=now,
            current_window_end=now,
            status=RunStatus.FAILED.value,
            started_at=now,
            completed_at=now,
            configuration={"rollback_decision_id": rollback_id},
            summary={"status": "failed", "error": str(error)[:1000]},
            error_message=str(error)[:2000],
        )
        alert = Alert(
            alert_id=_identifier("alert", [run_id, "rollback_readiness"]),
            monitoring_run_id=run_id,
            deduplication_key=f"rollback_readiness:{rollback_id}",
            alert_type="rollback_readiness",
            severity="critical",
            status=AlertStatus.OPEN.value,
            title="Rollback readiness verification failed",
            description="Rollback was not marked successful; inspect artifact and smoke inference.",
            metric_name="rollback.readiness",
            observed_value=0.0,
            threshold=1.0,
            model_version_id=incumbent.model_version_id,
            first_detected_at=now,
            last_detected_at=now,
            metadata_={"rollback_decision_id": rollback_id, "error": str(error)[:1000]},
        )
        await operations.add_promotion(failed_rollback)
        await operations.add_run(run, [])
        await operations.add_alert(alert)
        await operations.commit()
        raise RuntimeError("rollback readiness verification failed") from error
    rollback = ModelPromotionDecision(
        promotion_decision_id=rollback_id,
        candidate_model_version_id=incumbent.model_version_id,
        incumbent_model_version_id=failed.candidate_model_version_id,
        model_type=failed.model_type,
        decision="promote",
        decision_reason=f"manual rollback of {identifier}",
        gates={"rollback_artifact_valid": True},
        comparison_metrics={
            "rollback_of": identifier,
            "mlflow": tracking,
            "readiness_verification": {
                "database": "ready",
                "artifact": "verified",
                "alias": linkage,
                "smoke_recommendation_count": len(smoke),
                "status": "passed",
            },
        },
        approved_at=datetime.now(UTC),
        approved_by=approved_by,
    )
    await operations.add_promotion(rollback)
    await operations.commit()
    return rollback


async def evaluate_shadow(
    operations: MonitoringRepository,
    *,
    request_id: str | None,
    active_model_version: str,
    shadow_model_version: str,
    active_items: list[str],
    shadow_items: list[str],
    latency_ms: float | None = None,
    error: str | None = None,
    artifact_root: Path = Path("artifacts/shadow"),
) -> ShadowRun:
    started = perf_counter()
    identifier = _identifier(
        "shadow",
        [request_id, active_model_version, shadow_model_version, active_items, shadow_items],
    )
    existing = await operations.get_shadow(identifier)
    if existing:
        return existing
    metrics = compare_outputs(active_items, shadow_items) if not error else {}
    destination = artifact_root / identifier
    summary = {
        "shadow_run_id": identifier,
        "request_id": request_id,
        "active_model_version": active_model_version,
        "shadow_model_version": shadow_model_version,
        "status": "failed" if error else "completed",
        "metrics": metrics,
        "error": error,
    }
    if destination.exists():
        manifest_path = destination / "manifest.json"
        if not manifest_path.is_file():
            raise ArtifactError("shadow artifact manifest is missing")
        manifest = json.loads(manifest_path.read_text())
        for name, expected in manifest.get("files", {}).items():
            if sha256_file(destination / name) != expected:
                raise ArtifactError(f"shadow artifact checksum failed: {name}")
    else:
        destination.mkdir(parents=True)
        (destination / "summary.json").write_text(
            json.dumps(summary, sort_keys=True, indent=2) + "\n"
        )
        (destination / "report.md").write_text(
            "# Shadow comparison\n\nShadow output was not user-visible.\n"
        )
        files = {name: sha256_file(destination / name) for name in ("summary.json", "report.md")}
        (destination / "manifest.json").write_text(
            json.dumps(
                {"artifact_schema_version": "shadow-v1", "files": files},
                sort_keys=True,
                indent=2,
            )
            + "\n"
        )
    checksum = sha256_file(destination / "manifest.json")
    record = ShadowRun(
        shadow_run_id=identifier,
        recommendation_request_id=request_id,
        active_model_version_id=active_model_version,
        shadow_model_version_id=shadow_model_version,
        status="failed" if error else "completed",
        active_output={"items": active_items},
        shadow_output={"items": shadow_items},
        metrics=metrics,
        latency_ms=latency_ms if latency_ms is not None else (perf_counter() - started) * 1000,
        error_message=error,
        artifact_path=str(destination),
        artifact_checksum=checksum,
        generated_at=datetime.now(UTC),
    )
    await operations.add_shadow(record)
    await operations.commit()
    return record


async def record_pipeline_run(
    operations: MonitoringRepository, *, name: str, trigger: str, configuration: dict[str, Any]
) -> PipelineRun:
    identifier = _identifier("pipeline", [name, trigger, configuration])
    existing = await operations.get_pipeline_run(identifier)
    if existing:
        return existing
    run = PipelineRun(
        pipeline_run_id=identifier,
        pipeline_name=name,
        trigger_type=trigger,
        status=RunStatus.PENDING.value,
        configuration=configuration,
        result={},
    )
    await operations.add_pipeline_run(run)
    await operations.commit()
    return run

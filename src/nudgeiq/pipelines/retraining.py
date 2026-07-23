"""Idempotent validation-only retrieval candidate evaluation orchestration."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nudgeiq.models.data import SplitName
from nudgeiq.models.operations import PipelineRun, RunStatus
from nudgeiq.models.recommendation import EvaluationResult, TrainingStatus
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.pipelines.mlflow_tracking import safe_track
from nudgeiq.pipelines.service import evaluate_model_promotion, record_pipeline_run
from nudgeiq.recommendation.artifacts import load_model, sha256_file
from nudgeiq.recommendation.schemas import EligibilityPolicy
from nudgeiq.recommendation.service import (
    evaluate_persisted_model,
    model_version_id,
    train_from_persisted_split,
)
from nudgeiq.repositories.data import DataRepository
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.shadow.schemas import ShadowDeploymentConfiguration
from nudgeiq.shadow.service import create_shadow_deployment


def _policy(configuration: dict[str, Any]) -> EligibilityPolicy:
    values = configuration.get("eligibility", {})
    return EligibilityPolicy(
        exclude_inactive=bool(values.get("exclude_inactive", True)),
        exclude_purchased=bool(values.get("exclude_purchased", True)),
        exclude_all_interacted=bool(values.get("exclude_all_interacted", False)),
        exclusions=frozenset(str(value) for value in values.get("exclusions", [])),
    )


def _metrics(results: list[EvaluationResult]) -> dict[str, float]:
    lookup = {
        (row.metric_name, row.metric_k): float(row.metric_value)
        for row in results
        if row.user_segment == "all"
    }
    return {
        "recall_at_20": lookup.get(("recall", 20), 0.0),
        "user_coverage_at_20": lookup.get(("user_coverage", 20), 0.0),
        "catalog_coverage_at_20": lookup.get(("catalog_coverage", 20), 0.0),
        "ndcg_at_10": lookup.get(("ndcg", 10), 0.0),
    }


async def _stage(
    operations: MonitoringRepository,
    run: PipelineRun,
    name: str,
    status: str,
    details: dict[str, Any] | None = None,
) -> None:
    stages = dict(run.result.get("stages", {}))
    stages[name] = {
        "status": status,
        "at": datetime.now(UTC).isoformat(),
        **(details or {}),
    }
    run.result = {**run.result, "stages": stages}
    await operations.commit()


def _report(path: Path, result: dict[str, Any]) -> str:
    if path.exists():
        manifest = path / "manifest.json"
        if not manifest.is_file():
            raise ValueError("retraining report manifest is missing")
        return sha256_file(manifest)
    path.mkdir(parents=True)
    (path / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (path / "report.md").write_text(
        "# Retraining evaluation\n\n"
        "Candidate selection used persisted TRAIN for fitting and validation only for comparison. "
        "Activation still requires named manual approval.\n"
    )
    files = {name: sha256_file(path / name) for name in ("summary.json", "report.md")}
    (path / "manifest.json").write_text(
        json.dumps(
            {"artifact_schema_version": "retraining-evaluation-v1", "files": files},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return sha256_file(path / "manifest.json")


async def retraining_evaluation(
    operations: MonitoringRepository,
    models: RecommendationRepository,
    data: DataRepository,
    *,
    model_family: str,
    configuration: dict[str, Any],
    artifact_root: Path,
    mlflow_tracking_uri: str,
    source_dataset_version: str | None = None,
    incumbent_model_version: str | None = None,
) -> PipelineRun:
    """Train one retrieval baseline and compare it on validation; TEST is inaccessible."""
    if model_family != "retrieval":
        raise ValueError("operational retraining currently supports only the retrieval family")
    if configuration.get("validation_split", "validation") != "validation":
        raise ValueError("retraining evaluation is validation-only; TEST is prohibited")
    datasets = await data.list_datasets()
    dataset_version = source_dataset_version or (
        datasets[0].dataset_version_id if datasets else None
    )
    if not dataset_version or not await data.get_dataset(dataset_version):
        raise ValueError("an explicit or latest eligible persisted dataset is required")
    code_version = os.getenv("NUDGEIQ_CODE_VERSION", "unknown")
    identity = {
        "model_family": model_family,
        "dataset_version_id": dataset_version,
        "incumbent_model_version_id": incumbent_model_version,
        "configuration": configuration,
        "code_version": code_version,
        "schema_version": "retraining-evaluation-v1",
    }
    run = await record_pipeline_run(
        operations,
        name="retraining-evaluation",
        trigger="prefect_or_cli",
        configuration=identity,
    )
    run_identifier = run.pipeline_run_id
    if run.status in {
        RunStatus.COMPLETED.value,
        RunStatus.COMPLETED_WITH_WARNINGS.value,
    }:
        return run
    if run.status == RunStatus.RUNNING.value:
        raise RuntimeError(f"retraining evaluation is already running: {run.pipeline_run_id}")
    was_failed = run.status == RunStatus.FAILED.value
    run.status = RunStatus.RUNNING.value
    run.started_at = datetime.now(UTC)
    run.dataset_version_id = dataset_version
    run.retry_count += int(was_failed)
    run.result = {"stages": {}, "test_split_used": False}
    run.error_message = None
    await operations.commit()
    try:
        quality = await data.quality(dataset_version)
        failed_quality = [item for item in quality if not item.passed]
        critical_quality = [
            item
            for item in failed_quality
            if str(item.details.get("severity", "warning")) == "critical"
        ]
        insufficient_quality = [
            item for item in failed_quality if item.check_name in {"empty_dataset", "minimum_rows"}
        ]
        quality_status = (
            "failed"
            if critical_quality
            else "insufficient_data"
            if insufficient_quality
            else "completed_with_warnings"
            if failed_quality
            else "completed"
        )
        await _stage(
            operations,
            run,
            "source_data_quality",
            quality_status,
            {
                "checks": len(quality),
                "failed_checks": len(failed_quality),
                "critical_failures": len(critical_quality),
                "warning_failures": len(failed_quality) - len(critical_quality),
                "failed": [
                    {
                        "check": item.check_name,
                        "affected_rows": item.affected_row_count,
                        "severity": item.details.get("severity", "warning"),
                        "threshold": item.details.get("threshold"),
                    }
                    for item in failed_quality
                ],
                "continuation_decision": "stop"
                if critical_quality or insufficient_quality
                else "continue",
            },
        )
        if critical_quality:
            raise ValueError("critical source-data quality checks failed")
        if insufficient_quality:
            raise ValueError("source data is insufficient for retraining")
        training = await models.load_training_data(dataset_version)
        validation = await models.load_split(dataset_version, SplitName.VALIDATION)
        if any(event.split_name is not SplitName.TRAIN for event in training.events):
            raise ValueError("non-TRAIN event reached candidate fitting input")
        if any(event.split_name is not SplitName.VALIDATION for event in validation.events):
            raise ValueError("validation assignment verification failed")
        await _stage(
            operations,
            run,
            "temporal_split_verification",
            "completed",
            {
                "train_events": len(training.events),
                "validation_events": len(validation.events),
                "training_cutoff": training.maximum_timestamp.isoformat(),
            },
        )
        candidates = [
            item
            for item in await models.list_models()
            if item.dataset_version_id == dataset_version
            and item.training_status is TrainingStatus.COMPLETED
            and item.model_name == configuration.get("model_kind", "popularity")
        ]
        incumbent = (
            await models.get_model(incumbent_model_version)
            if incumbent_model_version
            else (candidates[0] if candidates else None)
        )
        run.source_model_version_id = incumbent.model_version_id if incumbent else None
        await _stage(
            operations,
            run,
            "incumbent_resolution",
            "completed",
            {"incumbent_model_version_id": run.source_model_version_id},
        )
        model_config = dict(configuration.get("model_configuration", {}))
        eligibility = dict(configuration.get("eligibility", {}))
        kind = str(configuration.get("model_kind", "popularity"))
        if kind != "popularity":
            raise ValueError("retrieval retraining currently supports model_kind=popularity only")
        candidate_id = model_version_id(
            "popularity",
            dataset_version,
            training.maximum_timestamp,
            model_config,
            eligibility,
            code_version,
        )
        candidate = await models.get_model(candidate_id)
        if candidate is None:
            candidate = await train_from_persisted_split(
                models,
                kind="popularity",
                dataset_version_id=dataset_version,
                configuration=model_config,
                artifact_root=artifact_root / "models",
                eligibility_configuration=eligibility,
                code_version=code_version,
            )
        elif candidate.training_status is not TrainingStatus.COMPLETED:
            raise ValueError("equivalent candidate exists but is not complete")
        if not candidate.artifact_path:
            raise ValueError("candidate artifact is unavailable")
        _, manifest = load_model(candidate.artifact_path)
        if manifest["manifest_checksum"] != candidate.artifact_checksum:
            raise ValueError("candidate artifact checksum mismatch")
        run.candidate_model_version_id = candidate.model_version_id
        await _stage(
            operations,
            run,
            "candidate_training_and_verification",
            "completed",
            {"candidate_model_version_id": candidate.model_version_id},
        )
        tracking = safe_track(
            tracking_uri=mlflow_tracking_uri,
            experiment_name="nudgeiq-retraining-evaluation",
            model_version_id=candidate.model_version_id,
            model_family=model_family,
            artifact_path=Path(candidate.artifact_path),
            parameters=candidate.configuration,
            metrics={},
            tags={"pipeline_run_id": run.pipeline_run_id, "selection_split": "validation"},
            linkage={
                "dataset_version": candidate.dataset_version_id,
                "artifact_checksum": candidate.artifact_checksum,
                "schema_version": candidate.schema_version,
                "code_version": candidate.code_version or "unknown",
                "feature_version": candidate.configuration.get(
                    "feature_set_version", "unavailable"
                ),
                "retrieval_configuration": candidate.configuration.get(
                    "retrieval_configuration_id", "unavailable"
                ),
                "training_split": "train",
                "validation_definition": "persisted validation assignments",
                "data_source_label": "synthetic"
                if "synthetic" in candidate.dataset_version_id
                else "real_source",
            },
            register=bool(configuration.get("register_mlflow_candidate", True)),
            alias="candidate",
        )
        await _stage(operations, run, "mlflow_linkage", tracking["status"], tracking)
        candidate_results = await evaluate_persisted_model(
            models,
            model_version_id=candidate.model_version_id,
            evaluated_split=SplitName.VALIDATION,
            policy=_policy(configuration),
        )
        await models.commit()
        candidate_metrics = _metrics(candidate_results)
        incumbent_metrics: dict[str, float] = {}
        if incumbent and incumbent.model_version_id != candidate.model_version_id:
            incumbent_results = await evaluate_persisted_model(
                models,
                model_version_id=incumbent.model_version_id,
                evaluated_split=SplitName.VALIDATION,
                policy=_policy(configuration),
            )
            await models.commit()
            incumbent_metrics = _metrics(incumbent_results)
        elif incumbent:
            incumbent_metrics = candidate_metrics.copy()
        await _stage(
            operations,
            run,
            "validation_comparison",
            "completed",
            {"candidate": candidate_metrics, "incumbent": incumbent_metrics},
        )
        promotion = await evaluate_model_promotion(
            operations,
            models,
            candidate_version=candidate.model_version_id,
            incumbent_version=incumbent.model_version_id if incumbent else None,
            model_type="retrieval",
            candidate_metrics=candidate_metrics,
            incumbent_metrics=incumbent_metrics,
            gate_configuration=dict(configuration.get("promotion_gates", {})),
            artifact_root=artifact_root / "promotion-decisions",
            test_split_used=False,
        )
        await _stage(
            operations,
            run,
            "promotion_gates",
            "completed",
            {
                "promotion_decision_id": promotion.promotion_decision_id,
                "decision": promotion.decision,
                "automatic_activation": False,
            },
        )
        shadow_deployment_id = None
        if promotion.decision == "shadow_only" and configuration.get(
            "create_shadow_when_shadow_only", False
        ):
            shadow_config = dict(configuration.get("shadow_deployment", {}))
            if not incumbent:
                raise ValueError("shadow-only deployment requires an incumbent")
            deployment = await create_shadow_deployment(
                operations,
                models,
                ShadowDeploymentConfiguration(
                    model_family=model_family,
                    active_model_version=incumbent.model_version_id,
                    shadow_model_version=candidate.model_version_id,
                    active_retrieval_configuration=str(
                        shadow_config["active_retrieval_configuration"]
                    ),
                    shadow_retrieval_configuration=str(
                        shadow_config["shadow_retrieval_configuration"]
                    ),
                    traffic_percentage=float(shadow_config.get("traffic_percentage", 10.0)),
                    eligibility=dict(shadow_config.get("eligibility", eligibility)),
                    configuration={
                        **dict(shadow_config.get("configuration", {})),
                        "promotion_decision_id": promotion.promotion_decision_id,
                    },
                ),
            )
            shadow_deployment_id = deployment.shadow_deployment_id
        result = {
            **run.result,
            "model_family": model_family,
            "dataset_version_id": dataset_version,
            "candidate_model_version_id": candidate.model_version_id,
            "incumbent_model_version_id": incumbent.model_version_id if incumbent else None,
            "candidate_metrics": candidate_metrics,
            "incumbent_metrics": incumbent_metrics,
            "promotion_decision_id": promotion.promotion_decision_id,
            "promotion_gate_result": promotion.decision,
            "manual_approval_required": True,
            "shadow_deployment_id": shadow_deployment_id,
            "mlflow": tracking,
            "test_split_used": False,
        }
        report_path = artifact_root / "retraining-evaluation" / run.pipeline_run_id
        result["artifact_path"] = str(report_path)
        result["artifact_checksum"] = _report(report_path, result)
        run.result = result
        run.status = (
            RunStatus.COMPLETED_WITH_WARNINGS.value
            if tracking["status"] == "warning" or failed_quality
            else RunStatus.COMPLETED.value
        )
        run.completed_at = datetime.now(UTC)
        await operations.commit()
        return run
    except Exception as error:
        await operations.rollback()
        persisted = await operations.get_pipeline_run(run_identifier)
        if persisted:
            persisted.status = RunStatus.FAILED.value
            persisted.error_message = str(error)[:2000]
            persisted.completed_at = datetime.now(UTC)
            persisted.result = {
                **persisted.result,
                "test_split_used": False,
                "incumbent_unchanged": True,
                "automatic_activation": False,
            }
            await operations.commit()
        raise

"""Registry-backed synthetic simulation, uplift training, evaluation, and policies."""

import json
import os
import time
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from nudgeiq.models.data import SplitName
from nudgeiq.models.recommendation import (
    AnalysisRun,
    EvaluationResult,
    ModelVersion,
    TrainingStatus,
)
from nudgeiq.models.uplift import TargetingPolicyVersion, UpliftDatasetVersion
from nudgeiq.recommendation.artifacts import ArtifactError, load_model, sha256_file
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.uplift.artifacts import load_uplift_dataset, save_uplift_dataset
from nudgeiq.uplift.metrics import evaluate_uplift
from nudgeiq.uplift.model import (
    TransformedOutcomeUplift,
    TwoModelUplift,
    UpliftModelConfiguration,
)
from nudgeiq.uplift.policy import (
    PolicyConfiguration,
    evaluate_policy,
    incremental_profit_scores,
    select_policy,
)
from nudgeiq.uplift.schemas import PromotionConfiguration
from nudgeiq.uplift.simulation import simulate_dataset, treatment_balance


async def build_uplift_dataset(
    repository: RecommendationRepository,
    *,
    dataset_version_id: str,
    promotion: PromotionConfiguration,
    artifact_root: Path,
) -> UpliftDatasetVersion:
    train = await repository.load_training_data(dataset_version_id)
    validation = await repository.load_split(dataset_version_id, SplitName.VALIDATION)
    dataset = simulate_dataset(dataset_version_id, train.events, validation.events, promotion)
    existing = await repository.get_uplift_dataset(dataset.uplift_dataset_version_id)
    if existing is not None:
        if existing.status is TrainingStatus.COMPLETED:
            if not existing.artifact_path:
                raise ArtifactError("completed uplift dataset has no artifact")
            _, verified = load_uplift_dataset(Path(existing.artifact_path))
            if verified["manifest_checksum"] != existing.artifact_checksum:
                raise ArtifactError("uplift dataset registry checksum mismatch")
            return existing
        recoverable_path = artifact_root / dataset.uplift_dataset_version_id
        if recoverable_path.exists():
            restored, verified = load_uplift_dataset(recoverable_path)
            if restored.uplift_dataset_version_id != dataset.uplift_dataset_version_id:
                raise ArtifactError("recoverable uplift artifact has a different version")
            existing.artifact_path = str(recoverable_path)
            existing.artifact_checksum = verified["manifest_checksum"]
            existing.hidden_artifact_checksum = verified["files"]["hidden-truth.parquet"]
            existing.status = TrainingStatus.COMPLETED
            existing.error_message = None
            await repository.commit()
            return existing
        raise FileExistsError(f"uplift dataset version exists with status {existing.status}")
    truth = {item.context_id: item for item in dataset.hidden_truth}
    summary = treatment_balance(dataset.rows)
    summary.update(
        {
            "label": "synthetic functional/causal simulation; not real-world causal evidence",
            "train_contexts": len(dataset.rows_for("train")),
            "validation_contexts": len(dataset.rows_for("validation")),
            "test_contexts_accessed": 0,
            "observed_purchase_rate": float(
                np.mean([row.observed_outcome for row in dataset.rows])
            ),
            "average_p_control_true_simulation_only": float(
                np.mean([item.p_control_true for item in truth.values()])
            ),
            "average_p_treated_true_simulation_only": float(
                np.mean([item.p_treated_true for item in truth.values()])
            ),
            "average_tau_true_simulation_only": float(
                np.mean([item.tau_true for item in truth.values()])
            ),
            "positive_effect_percentage_simulation_only": float(
                np.mean([item.tau_true > 0 for item in truth.values()])
            ),
            "negative_effect_percentage_simulation_only": float(
                np.mean([item.tau_true < 0 for item in truth.values()])
            ),
        }
    )
    destination = artifact_root / dataset.uplift_dataset_version_id
    if destination.exists():
        restored, verified = load_uplift_dataset(destination)
        if restored.uplift_dataset_version_id != dataset.uplift_dataset_version_id:
            raise ArtifactError("existing uplift dataset artifact has a different version")
        recovered = UpliftDatasetVersion(
            uplift_dataset_version_id=dataset.uplift_dataset_version_id,
            dataset_version_id=dataset_version_id,
            simulation_version=dataset.simulation_version,
            feature_set_version=dataset.feature_set_version,
            artifact_path=str(destination),
            artifact_checksum=verified["manifest_checksum"],
            hidden_artifact_checksum=verified["files"]["hidden-truth.parquet"],
            configuration=promotion.as_dict(),
            summary=summary,
            status=TrainingStatus.COMPLETED,
        )
        await repository.create_uplift_dataset(recovered)
        await repository.commit()
        return recovered
    record = UpliftDatasetVersion(
        uplift_dataset_version_id=dataset.uplift_dataset_version_id,
        dataset_version_id=dataset_version_id,
        simulation_version=dataset.simulation_version,
        feature_set_version=dataset.feature_set_version,
        artifact_path=None,
        artifact_checksum=None,
        hidden_artifact_checksum=None,
        configuration=promotion.as_dict(),
        summary=summary,
        status=TrainingStatus.PENDING,
    )
    await repository.create_uplift_dataset(record)
    await repository.commit()
    try:
        record.status = TrainingStatus.RUNNING
        await repository.commit()
        manifest = save_uplift_dataset(dataset, destination)
        restored, verified = load_uplift_dataset(destination)
        if len(restored.rows) != len(dataset.rows):
            raise ArtifactError("uplift dataset changed after reload")
        record.artifact_path = str(destination)
        record.artifact_checksum = verified["manifest_checksum"]
        record.hidden_artifact_checksum = manifest["files"]["hidden-truth.parquet"]
        record.status = TrainingStatus.COMPLETED
        await repository.commit()
        return record
    except Exception as error:
        await repository.rollback()
        record.status = TrainingStatus.FAILED
        record.error_message = str(error)[:2000]
        await repository.commit()
        raise


def uplift_model_version_id(
    model_name: str,
    uplift_dataset_version_id: str,
    configuration: UpliftModelConfiguration,
    code_version: str,
) -> str:
    payload = json.dumps(
        {
            "model": model_name,
            "uplift_dataset": uplift_dataset_version_id,
            "schema": "uplift-model-v1",
            "code": code_version,
            "configuration": asdict(configuration),
            "fit_split": "train",
            "test_access": False,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return model_name + "-" + sha256(payload.encode()).hexdigest()[:20]


async def train_uplift_model(
    repository: RecommendationRepository,
    *,
    uplift_dataset_version_id: str,
    approach: str,
    configuration: UpliftModelConfiguration,
    artifact_root: Path,
) -> ModelVersion:
    dataset_record = await repository.get_uplift_dataset(uplift_dataset_version_id)
    if not dataset_record or not dataset_record.artifact_path:
        raise ValueError("completed uplift dataset artifact is required")
    dataset, dataset_manifest = load_uplift_dataset(Path(dataset_record.artifact_path))
    if dataset_manifest["manifest_checksum"] != dataset_record.artifact_checksum:
        raise ArtifactError("uplift dataset registry checksum mismatch")
    model_types = {
        "two_model": TwoModelUplift,
        "transformed_outcome": TransformedOutcomeUplift,
    }
    if approach not in model_types:
        raise ValueError(f"unknown uplift approach: {approach}")
    code_version = os.getenv("NUDGEIQ_CODE_VERSION", "unknown")
    version = uplift_model_version_id(
        approach, uplift_dataset_version_id, configuration, code_version
    )
    existing = await repository.get_model(version)
    if existing is not None:
        if existing.training_status is TrainingStatus.COMPLETED:
            if not existing.artifact_path:
                raise ArtifactError("completed uplift model has no artifact")
            _, verified = load_model(existing.artifact_path)
            if verified["manifest_checksum"] != existing.artifact_checksum:
                raise ArtifactError("uplift model registry checksum mismatch")
            return existing
        raise FileExistsError(f"uplift model exists with status {existing.training_status}")
    train_rows = dataset.rows_for("train")
    record = ModelVersion(
        model_version_id=version,
        model_name=approach,
        model_type="uplift",
        algorithm="two_logistic_models" if approach == "two_model" else "ipw_transformed_outcome",
        dataset_version_id=dataset.source_dataset_version_id,
        split_configuration={"fit": "train", "selection": "validation", "test_access": False},
        artifact_path=None,
        artifact_checksum=None,
        configuration={
            "uplift_dataset_version_id": uplift_dataset_version_id,
            "model": asdict(configuration),
            "feature_order": list(dataset.feature_order),
            "synthetic": True,
        },
        training_started_at=datetime.now(UTC),
        training_status=TrainingStatus.PENDING,
        training_event_count=len(train_rows),
        training_user_count=len({row.user_id for row in train_rows}),
        training_item_count=len({row.item_id for row in train_rows}),
        schema_version="uplift-model-v1",
        code_version=code_version,
    )
    await repository.create_model(record)
    await repository.commit()
    destination = artifact_root / version
    try:
        await repository.mark_model(record, TrainingStatus.RUNNING)
        await repository.commit()
        model: Any = model_types[approach](configuration)
        began = time.perf_counter()
        model.fit(train_rows)
        model.model_version = version
        training_seconds = time.perf_counter() - began
        manifest = model.save(
            str(destination),
            {
                "uplift_dataset_version_id": uplift_dataset_version_id,
                "source_dataset_version_id": dataset.source_dataset_version_id,
                "feature_order": list(dataset.feature_order),
                "configuration": asdict(configuration),
                "training_contexts": len(train_rows),
                "training_seconds": training_seconds,
                "fit_split": "train",
                "test_access": False,
                "synthetic_causal_results": True,
            },
        )
        restored: Any
        restored, verified = load_model(destination)
        if verified["manifest_checksum"] != manifest["manifest_checksum"]:
            raise ArtifactError("uplift model checksum verification failed")
        validation_rows = dataset.rows_for("validation")
        if not np.array_equal(
            model.predict_uplift(validation_rows), restored.predict_uplift(validation_rows)
        ):
            raise ArtifactError("uplift predictions changed after reload")
        await repository.mark_model(
            record,
            TrainingStatus.COMPLETED,
            artifact_path=str(destination),
            artifact_checksum=manifest["manifest_checksum"],
        )
        await repository.commit()
        return record
    except Exception as error:
        await repository.rollback()
        await repository.mark_model(record, TrainingStatus.FAILED, error_message=str(error)[:2000])
        await repository.commit()
        raise


async def evaluate_uplift_model(
    repository: RecommendationRepository,
    *,
    model_version_id: str,
    evaluated_split: str,
    output_root: Path,
) -> dict[str, Any]:
    if evaluated_split != "validation":
        raise ValueError("Milestone 6 model selection is validation-only; TEST is locked")
    record = await repository.get_model(model_version_id)
    if not record or record.model_type != "uplift" or not record.artifact_path:
        raise ValueError("completed uplift model is required")
    dataset_record = await repository.get_uplift_dataset(
        record.configuration["uplift_dataset_version_id"]
    )
    if not dataset_record or not dataset_record.artifact_path:
        raise ValueError("uplift dataset artifact is unavailable")
    dataset, dataset_manifest = load_uplift_dataset(
        Path(dataset_record.artifact_path), include_hidden_truth=True
    )
    if dataset_manifest["manifest_checksum"] != dataset_record.artifact_checksum:
        raise ArtifactError("uplift dataset registry checksum mismatch")
    model: Any
    model, model_manifest = load_model(record.artifact_path)
    if model_manifest["manifest_checksum"] != record.artifact_checksum:
        raise ArtifactError("uplift model registry checksum mismatch")
    rows = dataset.rows_for("validation")
    scores = model.predict_uplift(rows)
    truth = {item.context_id: item.tau_true for item in dataset.hidden_truth}
    report = evaluate_uplift(rows, scores, truth)
    report.update(
        {
            "model_version_id": model_version_id,
            "uplift_dataset_version_id": dataset.uplift_dataset_version_id,
            "evaluated_split": "validation",
            "test_access": False,
            "label": "synthetic simulation diagnostics; not real-world causal evidence",
        }
    )
    destination = output_root / model_version_id / "validation"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    evaluation_manifest = {
        "artifact_schema_version": "uplift-evaluation-v1",
        "model_version_id": model_version_id,
        "uplift_dataset_version_id": dataset.uplift_dataset_version_id,
        "evaluated_split": "validation",
        "synthetic": True,
        "test_access": False,
        "files": {"metrics.json": sha256_file(destination / "metrics.json")},
    }
    (destination / "manifest.json").write_text(
        json.dumps(evaluation_manifest, indent=2, sort_keys=True) + "\n"
    )
    metrics = {
        name: value
        for name, value in report.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    results = []
    configuration = {"split": "validation", "synthetic": True, "test_access": False}
    for name, value in metrics.items():
        digest = sha256(f"{model_version_id}:validation:{name}".encode()).hexdigest()[:28]
        results.append(
            EvaluationResult(
                evaluation_id="eval-" + digest,
                model_version_id=model_version_id,
                dataset_version_id=record.dataset_version_id,
                evaluated_split="validation",
                metric_name=name,
                metric_k=None,
                metric_value=float(value),
                user_segment="all",
                sample_size=len(rows),
                evaluation_configuration=configuration,
            )
        )
    await repository.add_evaluation_results(results)
    await repository.commit()
    return report


async def build_targeting_policy(
    repository: RecommendationRepository,
    *,
    model_version_id: str,
    configuration: PolicyConfiguration,
    artifact_root: Path,
) -> TargetingPolicyVersion:
    model_record = await repository.get_model(model_version_id)
    if not model_record or not model_record.artifact_path:
        raise ValueError("completed uplift model is required")
    dataset_record = await repository.get_uplift_dataset(
        model_record.configuration["uplift_dataset_version_id"]
    )
    if not dataset_record or not dataset_record.artifact_path:
        raise ValueError("uplift dataset is unavailable")
    dataset, _ = load_uplift_dataset(Path(dataset_record.artifact_path))
    model: Any
    model, _ = load_model(model_record.artifact_path)
    rows = dataset.rows_for("validation")
    uplift = model.predict_uplift(rows)
    treated_probability = model.predict_treated(rows)
    propensity = model.predict_propensity(rows)
    profit = incremental_profit_scores(rows, uplift, treated_probability, dataset.promotion)
    expected_costs = np.asarray(
        [
            probability * row.expected_order_value * dataset.promotion.discount_percentage
            for row, probability in zip(rows, treated_probability, strict=True)
        ]
    )
    decisions = select_policy(
        rows, uplift, propensity, profit, configuration, expected_costs=expected_costs
    )
    summary = evaluate_policy(rows, decisions, dataset.promotion.gross_margin_rate)
    no_offer = evaluate_policy(
        rows, np.zeros(len(rows), dtype=int), dataset.promotion.gross_margin_rate
    )
    summary.update(
        {
            "incremental_conversions_over_no_promotion_ipw": (
                summary["estimated_conversions_ipw"] - no_offer["estimated_conversions_ipw"]
            ),
            "incremental_revenue_over_no_promotion_ipw": (
                summary["estimated_revenue_ipw"] - no_offer["estimated_revenue_ipw"]
            ),
            "net_profit_lift_over_no_promotion_ipw": (
                summary["estimated_net_profit_ipw"] - no_offer["estimated_net_profit_ipw"]
            ),
            "expected_incremental_conversions": float(np.sum(decisions * uplift)),
            "expected_incremental_revenue": float(
                np.sum(
                    decisions
                    * uplift
                    * np.asarray([row.expected_order_value for row in rows])
                    * dataset.promotion.gross_margin_rate
                )
            ),
            "expected_promotion_cost": float(np.sum(decisions * expected_costs)),
            "expected_incremental_profit": float(np.sum(decisions * profit)),
            "unused_budget": (
                configuration.maximum_budget - float(np.sum(decisions * expected_costs))
                if configuration.maximum_budget is not None
                else None
            ),
        }
    )
    payload = {
        "configuration": asdict(configuration),
        "summary": summary,
        "model_version_id": model_version_id,
        "uplift_dataset_version_id": dataset.uplift_dataset_version_id,
        "evaluated_split": "validation",
        "synthetic": True,
        "test_access": False,
    }
    policy_id = (
        "targeting-policy-" + sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]
    )
    existing = await repository.get_targeting_policy(policy_id)
    if existing is not None:
        if not existing.artifact_path:
            raise ArtifactError("completed targeting policy has no artifact")
        manifest_path = Path(existing.artifact_path) / "manifest.json"
        if not manifest_path.is_file() or sha256_file(manifest_path) != existing.artifact_checksum:
            raise ArtifactError("targeting policy registry checksum mismatch")
        return existing
    destination = artifact_root / policy_id
    if destination.exists():
        policy_path = destination / "policy.json"
        manifest_path = destination / "manifest.json"
        if not policy_path.is_file() or not manifest_path.is_file():
            raise ArtifactError("existing targeting policy artifact is incomplete")
        if json.loads(policy_path.read_text()) != payload:
            raise ArtifactError("existing targeting policy payload does not match version identity")
        recovered = TargetingPolicyVersion(
            targeting_policy_version_id=policy_id,
            model_version_id=model_version_id,
            dataset_version_id=model_record.dataset_version_id,
            artifact_path=str(destination),
            artifact_checksum=sha256_file(manifest_path),
            configuration=asdict(configuration),
            summary=summary,
            status=TrainingStatus.COMPLETED,
        )
        await repository.create_targeting_policy(recovered)
        await repository.commit()
        return recovered
    record = TargetingPolicyVersion(
        targeting_policy_version_id=policy_id,
        model_version_id=model_version_id,
        dataset_version_id=model_record.dataset_version_id,
        artifact_path=None,
        artifact_checksum=None,
        configuration=asdict(configuration),
        summary=summary,
        status=TrainingStatus.PENDING,
    )
    await repository.create_targeting_policy(record)
    await repository.commit()
    try:
        record.status = TrainingStatus.RUNNING
        await repository.commit()
        destination.mkdir(parents=True)
        (destination / "policy.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )
        checksum = sha256_file(destination / "policy.json")
        manifest = {"files": {"policy.json": checksum}, "policy_version_id": policy_id}
        (destination / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        record.artifact_path = str(destination)
        record.artifact_checksum = sha256_file(destination / "manifest.json")
        record.status = TrainingStatus.COMPLETED
        await repository.commit()
        return record
    except Exception as error:
        await repository.rollback()
        record.status = TrainingStatus.FAILED
        record.error_message = str(error)[:2000]
        await repository.commit()
        raise


async def tune_uplift_models(
    repository: RecommendationRepository,
    *,
    uplift_dataset_version_id: str,
    artifact_root: Path,
    model_artifact_root: Path,
) -> dict[str, Any]:
    """Bounded validation-only selection using observed-outcome Qini."""
    configurations = [
        ("two_model", UpliftModelConfiguration(regularization=0.5)),
        ("two_model", UpliftModelConfiguration(regularization=1.0)),
        ("transformed_outcome", UpliftModelConfiguration(n_estimators=60, max_depth=4)),
        ("transformed_outcome", UpliftModelConfiguration(n_estimators=100, max_depth=5)),
    ]
    run_id = (
        "uplift-tuning-"
        + sha256(f"{uplift_dataset_version_id}:observed-qini-v1".encode()).hexdigest()[:20]
    )
    existing = await repository.get_analysis_run(run_id)
    if existing and existing.status is TrainingStatus.COMPLETED and existing.summary:
        return existing.summary
    dataset_record = await repository.get_uplift_dataset(uplift_dataset_version_id)
    if not dataset_record or not dataset_record.artifact_path:
        raise ValueError("completed uplift dataset is required")
    dataset, _ = load_uplift_dataset(Path(dataset_record.artifact_path))
    validation = dataset.rows_for("validation")
    trials: list[dict[str, Any]] = []
    run = AnalysisRun(
        run_id=run_id,
        run_type="uplift_tuning",
        dataset_version_id=dataset.source_dataset_version_id,
        evaluated_split="validation",
        status=TrainingStatus.RUNNING,
        configuration={
            "primary_metric": "observed_outcome_qini",
            "maximum_trials": 4,
            "test_access": False,
            "hidden_truth_used_for_selection": False,
        },
        summary=None,
    )
    if existing is None:
        await repository.create_analysis_run(run)
        await repository.commit()
    try:
        for approach, configuration in configurations:
            started = time.perf_counter()
            try:
                model_record = await train_uplift_model(
                    repository,
                    uplift_dataset_version_id=uplift_dataset_version_id,
                    approach=approach,
                    configuration=configuration,
                    artifact_root=model_artifact_root,
                )
                model: Any
                model, _ = load_model(model_record.artifact_path or "")
                scores = model.predict_uplift(validation)
                metrics = evaluate_uplift(validation, scores, truth=None)
                trials.append(
                    {
                        "trial_id": sha256(
                            json.dumps([approach, asdict(configuration)], sort_keys=True).encode()
                        ).hexdigest()[:16],
                        "approach": approach,
                        "configuration": asdict(configuration),
                        "model_version_id": model_record.model_version_id,
                        "qini_coefficient": metrics["qini_coefficient"],
                        "uplift_at_20pct": metrics["uplift_at_20pct"],
                        "runtime_seconds": time.perf_counter() - started,
                        "status": "completed",
                    }
                )
            except Exception as error:
                trials.append(
                    {
                        "approach": approach,
                        "configuration": asdict(configuration),
                        "runtime_seconds": time.perf_counter() - started,
                        "status": "failed",
                        "failure_reason": str(error),
                    }
                )
        completed = [trial for trial in trials if trial["status"] == "completed"]
        if not completed:
            raise RuntimeError("all uplift tuning trials failed")
        selected = sorted(
            completed,
            key=lambda trial: (
                -float(trial["qini_coefficient"]),
                -float(trial["uplift_at_20pct"]),
                trial["approach"],
                trial["trial_id"],
            ),
        )[0]
        summary = {
            "run_id": run_id,
            "uplift_dataset_version_id": uplift_dataset_version_id,
            "evaluated_split": "validation",
            "primary_metric": "observed_outcome_qini",
            "selection_rule": [
                "highest observed-outcome Qini",
                "highest uplift@20%",
                "lexical approach and deterministic trial ID",
            ],
            "selected": selected,
            "trials": trials,
            "test_access": False,
            "hidden_truth_used_for_selection": False,
            "label": "synthetic workflow verification; not real-world causal evidence",
        }
        destination = artifact_root / run_id
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "trials.json").write_text(
            json.dumps(trials, indent=2, sort_keys=True) + "\n"
        )
        (destination / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        files = {name: sha256_file(destination / name) for name in ("trials.json", "summary.json")}
        (destination / "manifest.json").write_text(
            json.dumps({"run_id": run_id, "files": files}, indent=2, sort_keys=True) + "\n"
        )
        run.summary = summary
        run.artifact_path = str(destination)
        run.artifact_checksum = sha256_file(destination / "manifest.json")
        run.status = TrainingStatus.COMPLETED
        await repository.commit()
        return summary
    except Exception as error:
        await repository.rollback()
        run.status = TrainingStatus.FAILED
        run.error_message = str(error)[:2000]
        await repository.commit()
        raise


async def compare_policies(
    repository: RecommendationRepository, model_version_id: str
) -> dict[str, Any]:
    record = await repository.get_model(model_version_id)
    if not record or not record.artifact_path:
        raise ValueError("completed uplift model is required")
    dataset_record = await repository.get_uplift_dataset(
        record.configuration["uplift_dataset_version_id"]
    )
    if not dataset_record or not dataset_record.artifact_path:
        raise ValueError("uplift dataset is unavailable")
    dataset, _ = load_uplift_dataset(Path(dataset_record.artifact_path), include_hidden_truth=True)
    model: Any
    model, _ = load_model(record.artifact_path)
    rows = dataset.rows_for("validation")
    uplift = model.predict_uplift(rows)
    treated_probability = model.predict_treated(rows)
    propensity = model.predict_propensity(rows)
    profit = incremental_profit_scores(rows, uplift, treated_probability, dataset.promotion)
    expected_costs = np.asarray(
        [
            probability * row.expected_order_value * dataset.promotion.discount_percentage
            for row, probability in zip(rows, treated_probability, strict=True)
        ]
    )
    policies = {
        "no_promotion": PolicyConfiguration("none"),
        "offer_to_all": PolicyConfiguration("all"),
        "random_50pct": PolicyConfiguration("random", maximum_target_fraction=0.5),
        "highest_propensity": PolicyConfiguration("propensity", maximum_target_fraction=0.5),
        "highest_estimated_uplift": PolicyConfiguration("uplift", maximum_target_fraction=0.5),
        "highest_incremental_profit": PolicyConfiguration("profit", maximum_target_fraction=0.5),
        "budget_constrained_profit": PolicyConfiguration(
            "profit", maximum_target_fraction=0.5, maximum_budget=100.0
        ),
    }
    results = {
        name: evaluate_policy(
            rows,
            select_policy(
                rows,
                uplift,
                propensity,
                profit,
                configuration,
                expected_costs=expected_costs,
            ),
            dataset.promotion.gross_margin_rate,
        )
        for name, configuration in policies.items()
    }
    truth = {item.context_id: item.tau_true for item in dataset.hidden_truth}
    oracle_scores = np.asarray([truth[row.context_id] for row in rows])
    results["oracle_true_uplift_simulation_only_not_deployable"] = evaluate_policy(
        rows,
        select_policy(
            rows,
            oracle_scores,
            propensity,
            oracle_scores,
            PolicyConfiguration("uplift", maximum_target_fraction=0.5),
        ),
    )
    baseline = results["no_promotion"]["estimated_net_profit_ipw"]
    all_profit = results["offer_to_all"]["estimated_net_profit_ipw"]
    for result in results.values():
        result["profit_lift_over_no_promotion"] = result["estimated_net_profit_ipw"] - baseline
        result["profit_lift_over_offer_to_all"] = result["estimated_net_profit_ipw"] - all_profit
    return {
        "model_version_id": model_version_id,
        "evaluated_split": "validation",
        "test_access": False,
        "synthetic": True,
        "policies": results,
    }

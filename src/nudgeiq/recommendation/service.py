"""Production orchestration for the intentionally simple offline baselines."""

import csv
import json
import os
import time
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from nudgeiq.models.data import SplitName
from nudgeiq.models.recommendation import (
    AnalysisRun,
    EvaluationResult,
    ModelVersion,
    TrainingStatus,
)
from nudgeiq.recommendation.artifacts import load_model
from nudgeiq.recommendation.evaluator import evaluate_at_k, user_segments
from nudgeiq.recommendation.item_cf import ItemCFRecommender
from nudgeiq.recommendation.matrix_factorization import MatrixFactorizationRecommender
from nudgeiq.recommendation.popularity import CategoryPopularityRecommender, PopularityRecommender
from nudgeiq.recommendation.schemas import EligibilityPolicy
from nudgeiq.recommendation.tuning import build_trials, select_best_trial
from nudgeiq.repositories.recommendation import RecommendationRepository

ModelKind = Literal["popularity", "category_popularity", "item_cf", "matrix_factorization"]


def model_version_id(
    kind: ModelKind,
    dataset_version_id: str,
    cutoff: datetime,
    configuration: dict[str, Any],
    eligibility_configuration: dict[str, Any] | None = None,
    code_version: str | None = None,
) -> str:
    """Stable identity based on data version, schema, code policy, and configuration."""
    payload = json.dumps(
        {
            "model_type": kind,
            "dataset_version_id": dataset_version_id,
            "schema_version": "recommendation-v1",
            "code_version": code_version or "unknown",
            "training_cutoff": cutoff.isoformat(),
            "configuration": configuration,
            "eligibility_configuration": eligibility_configuration or {},
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"{kind}-{sha256(payload.encode()).hexdigest()[:20]}"


def build_model(kind: ModelKind, configuration: dict[str, Any]) -> Any:
    """Construct an unfitted recommender; ranking uses this for historical TRAIN prefixes."""
    if kind == "popularity":
        return PopularityRecommender(**configuration)
    if kind == "category_popularity":
        return CategoryPopularityRecommender(**configuration)
    if kind == "item_cf":
        return ItemCFRecommender(**configuration)
    return MatrixFactorizationRecommender(**configuration)


async def train_from_persisted_split(
    repository: RecommendationRepository,
    *,
    kind: ModelKind,
    dataset_version_id: str,
    configuration: dict[str, Any],
    artifact_root: Path,
    cutoff: datetime | None = None,
    eligibility_configuration: dict[str, Any] | None = None,
    code_version: str | None = None,
) -> ModelVersion:
    """Load persisted TRAIN only, register lifecycle, then write and verify an artifact."""
    training = await repository.load_training_data(dataset_version_id, cutoff)
    effective_cutoff = cutoff or training.maximum_timestamp
    resolved_code_version = code_version or os.getenv("NUDGEIQ_CODE_VERSION", "unknown")
    registry_configuration = {
        "model": configuration,
        "eligibility": eligibility_configuration or {},
        "training_cutoff": effective_cutoff.isoformat(),
    }
    version = model_version_id(
        kind,
        dataset_version_id,
        effective_cutoff,
        configuration,
        eligibility_configuration,
        resolved_code_version,
    )
    existing = await repository.get_model(version)
    if existing is not None:
        raise FileExistsError(f"model version already registered: {version}")
    now = datetime.now(UTC)
    record = ModelVersion(
        model_version_id=version,
        model_name=kind,
        model_type="matrix_factorization" if kind == "matrix_factorization" else "baseline",
        algorithm="implicit_als" if kind == "matrix_factorization" else kind,
        dataset_version_id=dataset_version_id,
        split_configuration=training.split_configuration,
        artifact_path=None,
        artifact_checksum=None,
        configuration=registry_configuration,
        training_started_at=now,
        training_status=TrainingStatus.PENDING,
        training_event_count=len(training.events),
        training_user_count=training.user_count,
        training_item_count=training.item_count,
        schema_version="recommendation-v1",
        code_version=resolved_code_version,
    )
    await repository.create_model(record)
    await repository.commit()
    try:
        await repository.mark_model(record, TrainingStatus.RUNNING)
        await repository.commit()
        model = build_model(kind, configuration).fit(
            training.events, training.active_items, effective_cutoff
        )
        # Service identity is authoritative and includes persisted-dataset context.
        model.model_version = version
        destination = artifact_root / kind / version
        manifest = model.save(
            str(destination),
            {
                "dataset_version_id": dataset_version_id,
                "split_name": "train",
                "split_configuration": training.split_configuration,
                "training_cutoff": effective_cutoff.isoformat(),
                "configuration": configuration,
                "training_event_count": len(training.events),
                "training_user_count": training.user_count,
                "training_item_count": training.item_count,
                "training_timestamp_range": [
                    training.minimum_timestamp.isoformat(),
                    training.maximum_timestamp.isoformat(),
                ],
                "event_weights": model.weights,
                "eligibility_configuration": eligibility_configuration or {},
                "schema_version": "recommendation-v1",
                "code_version": resolved_code_version,
            },
        )
        # A full reload is the final checksum and compatibility verification before completion.
        _, verified_manifest = load_model(str(destination), type(model))
        if verified_manifest["manifest_checksum"] != manifest["manifest_checksum"]:
            raise ValueError("artifact manifest checksum verification failed after writing")
        await repository.mark_model(
            record,
            TrainingStatus.COMPLETED,
            artifact_path=str(destination),
            artifact_checksum=str(manifest["manifest_checksum"]),
        )
        await repository.commit()
    except Exception as error:
        await repository.rollback()
        await repository.mark_model(record, TrainingStatus.FAILED, error_message=str(error)[:2000])
        await repository.commit()
        raise
    return record


async def evaluate_persisted_model(
    repository: RecommendationRepository,
    *,
    model_version_id: str,
    evaluated_split: SplitName,
    policy: EligibilityPolicy,
    relevance_mode: str = "purchase",
    ks: tuple[int, ...] = (5, 10, 20),
    low_history_threshold: int = 5,
) -> list[EvaluationResult]:
    """Evaluate a saved model only against an explicit persisted later split."""
    if evaluated_split not in {SplitName.VALIDATION, SplitName.TEST}:
        raise ValueError("evaluated split must be validation or test")
    record = await repository.get_model(model_version_id)
    if (
        record is None
        or record.training_status is not TrainingStatus.COMPLETED
        or not record.artifact_path
    ):
        raise ValueError("completed model artifact is required for evaluation")
    train = await repository.load_training_data(record.dataset_version_id)
    future = await repository.load_split(record.dataset_version_id, evaluated_split)
    model: Any
    model, manifest = load_model(record.artifact_path)
    if manifest.get("manifest_checksum") != record.artifact_checksum:
        raise ValueError("artifact manifest checksum does not match model registry")
    if manifest.get("dataset_version_id") != record.dataset_version_id:
        raise ValueError("artifact dataset version does not match model registry")
    policy_config = {
        "exclude_inactive": policy.exclude_inactive,
        "exclude_purchased": policy.exclude_purchased,
        "exclude_all_interacted": policy.exclude_all_interacted,
        "exclusions": sorted(policy.exclusions),
    }
    config = {
        "dataset_version_id": record.dataset_version_id,
        "model_version_id": model_version_id,
        "eligibility": policy_config,
        "relevance_mode": relevance_mode,
        "ks": list(ks),
        "evaluated_split": evaluated_split.value,
        "segment_thresholds": {"low_history_interactions_below": low_history_threshold},
    }
    results: list[EvaluationResult] = []
    segmented = {"all": future.events} | user_segments(
        train.events, future.events, low_history_threshold
    )
    for segment, segment_events in segmented.items():
        segment_users = len({event.user_id for event in segment_events})
        count_digest = sha256(
            repr(
                (
                    model_version_id,
                    evaluated_split.value,
                    "segment_user_count",
                    segment,
                    config,
                )
            ).encode()
        ).hexdigest()[:28]
        results.append(
            EvaluationResult(
                evaluation_id=f"eval-{count_digest}",
                model_version_id=model_version_id,
                dataset_version_id=record.dataset_version_id,
                evaluated_split=evaluated_split.value,
                metric_name="segment_user_count",
                metric_k=None,
                metric_value=float(segment_users),
                user_segment=segment,
                sample_size=segment_users,
                evaluation_configuration=config,
            )
        )
        if not segment_events:
            continue
        for k in ks:
            summary = evaluate_at_k(model, train.events, segment_events, k, relevance_mode, policy)
            values = summary.metrics | {
                f"exclusion_count:{reason}": float(count)
                for reason, count in summary.exclusions.items()
            }
            for name, value in values.items():
                digest = sha256(
                    repr(
                        (model_version_id, evaluated_split.value, name, k, segment, config)
                    ).encode()
                ).hexdigest()[:28]
                results.append(
                    EvaluationResult(
                        evaluation_id=f"eval-{digest}",
                        model_version_id=model_version_id,
                        dataset_version_id=record.dataset_version_id,
                        evaluated_split=evaluated_split.value,
                        metric_name=name,
                        metric_k=k,
                        metric_value=value,
                        user_segment=segment,
                        sample_size=summary.sample_size,
                        evaluation_configuration=config
                        | {"unavailable_metrics": summary.unavailable_metrics or {}},
                    )
                )
    await repository.add_evaluation_results(results)
    return results


def _metric_value(results: list[EvaluationResult], name: str, k: int) -> float:
    for result in results:
        if result.user_segment == "all" and result.metric_name == name and result.metric_k == k:
            return float(result.metric_value)
    return 0.0


def _artifact_size(path: str | None) -> int:
    if not path:
        return 0
    return sum(file.stat().st_size for file in Path(path).rglob("*") if file.is_file())


async def tune_als_from_persisted_split(
    repository: RecommendationRepository,
    *,
    dataset_version_id: str,
    search: dict[str, Any],
    artifact_root: Path,
    policy: EligibilityPolicy,
    maximum_trials: int = 12,
) -> dict[str, Any]:
    """Train only persisted TRAIN rows and select solely from persisted validation metrics."""
    training = await repository.load_training_data(dataset_version_id)
    trials = build_trials(dataset_version_id, search, maximum_trials)
    run_payload = json.dumps(
        {"dataset": dataset_version_id, "trials": [trial.configuration for trial in trials]},
        sort_keys=True,
    )
    run_id = f"als-tuning-{sha256(run_payload.encode()).hexdigest()[:20]}"
    if await repository.get_analysis_run(run_id):
        raise FileExistsError(f"tuning run already exists: {run_id}")
    destination = artifact_root / run_id
    destination.mkdir(parents=True, exist_ok=False)
    run = AnalysisRun(
        run_id=run_id,
        run_type="als_tuning",
        dataset_version_id=dataset_version_id,
        evaluated_split=SplitName.VALIDATION.value,
        status=TrainingStatus.RUNNING,
        configuration={
            "search": search,
            "maximum_trials": maximum_trials,
            "selection": "NDCG@10, Recall@20, user coverage, factors, trial ID",
        },
        summary=None,
        artifact_path=str(destination),
        artifact_checksum=None,
    )
    await repository.create_analysis_run(run)
    await repository.commit()
    outcomes: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for index, trial in enumerate(trials):
            began = time.perf_counter()
            try:
                model = await train_from_persisted_split(
                    repository,
                    kind="matrix_factorization",
                    dataset_version_id=dataset_version_id,
                    configuration=trial.configuration,
                    artifact_root=destination / "models",
                    eligibility_configuration={"tuning_run_id": run_id},
                    code_version=f"tuning-{run_id}-{index}",
                )
                training_seconds = time.perf_counter() - began
                evaluation_started = time.perf_counter()
                results = await evaluate_persisted_model(
                    repository,
                    model_version_id=model.model_version_id,
                    evaluated_split=SplitName.VALIDATION,
                    policy=policy,
                )
                await repository.commit()
                outcomes.append(
                    {
                        "trial_id": trial.trial_id,
                        "configuration": trial.configuration,
                        "status": "completed",
                        "model_version_id": model.model_version_id,
                        "metrics": {
                            "ndcg@10": _metric_value(results, "ndcg", 10),
                            "recall@20": _metric_value(results, "recall", 20),
                            "user_coverage@10": _metric_value(results, "user_coverage", 10),
                            "catalog_coverage@10": _metric_value(results, "catalog_coverage", 10),
                        },
                        "training_seconds": training_seconds,
                        "evaluation_seconds": time.perf_counter() - evaluation_started,
                        "artifact_size_bytes": _artifact_size(model.artifact_path),
                    }
                )
            except Exception as error:
                outcomes.append(
                    {
                        "trial_id": trial.trial_id,
                        "configuration": trial.configuration,
                        "status": "failed",
                        "failure_reason": str(error)[:2000],
                    }
                )
        selected = select_best_trial(outcomes)
        summary = {
            "run_id": run_id,
            "label": "validation-only tuning; synthetic runs are functional verification only",
            "dataset_version_id": dataset_version_id,
            "training_cutoff": training.maximum_timestamp.isoformat(),
            "trials": outcomes,
            "selected": selected,
            "total_seconds": time.perf_counter() - started,
        }
        (destination / "trials.json").write_text(
            json.dumps(outcomes, indent=2, sort_keys=True) + "\n"
        )
        with (destination / "trials.csv").open("w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "trial_id",
                    "status",
                    "model_version_id",
                    "configuration",
                    "metrics",
                    "training_seconds",
                    "evaluation_seconds",
                    "artifact_size_bytes",
                    "failure_reason",
                ],
            )
            writer.writeheader()
            writer.writerows(outcomes)
        (destination / "selected-config.json").write_text(
            json.dumps(selected, indent=2, sort_keys=True) + "\n"
        )
        (destination / "summary.md").write_text(
            f"# ALS tuning\n\nSelected `{selected['trial_id']}` by validation NDCG@10.\n"
        )
        manifest_path = destination / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "schema": "als-tuning-v1",
                    "run_id": run_id,
                    "files": {
                        name: sha256((destination / name).read_bytes()).hexdigest()
                        for name in (
                            "trials.json",
                            "trials.csv",
                            "selected-config.json",
                            "summary.md",
                        )
                    },
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        run.status = TrainingStatus.COMPLETED
        run.summary = summary
        run.artifact_checksum = sha256(manifest_path.read_bytes()).hexdigest()
        await repository.commit()
        return summary
    except Exception as error:
        await repository.rollback()
        run.status = TrainingStatus.FAILED
        run.error_message = str(error)[:2000]
        await repository.commit()
        raise

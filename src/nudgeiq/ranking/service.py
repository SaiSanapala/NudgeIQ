"""Registry-backed ranking training, tuning, and validation evaluation."""

import json
import os
import time
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import numpy as np

from nudgeiq.models.recommendation import (
    AnalysisRun,
    EvaluationResult,
    ModelVersion,
    TrainingStatus,
)
from nudgeiq.ranking.artifacts import load_ranking_dataset
from nudgeiq.ranking.evaluator import evaluate_rankings
from nudgeiq.ranking.model import LambdaMARTRanker, RankerConfiguration
from nudgeiq.recommendation.artifacts import ArtifactError, load_model, sha256_file
from nudgeiq.repositories.recommendation import RecommendationRepository


def ranker_version_id(
    ranking_dataset_version_id: str,
    retrieval_configuration_id: str,
    feature_set_version: str,
    configuration: RankerConfiguration,
    code_version: str,
) -> str:
    payload = json.dumps(
        {
            "model_type": "lambdamart",
            "ranking_dataset_version_id": ranking_dataset_version_id,
            "retrieval_configuration_id": retrieval_configuration_id,
            "feature_set_version": feature_set_version,
            "schema_version": "ranking-model-v1",
            "code_version": code_version,
            "configuration": asdict(configuration),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return "lambdamart-" + sha256(payload.encode()).hexdigest()[:20]


async def train_ranker(
    repository: RecommendationRepository,
    *,
    ranking_dataset_version_id: str,
    configuration: RankerConfiguration,
    artifact_root: Path,
    code_version: str | None = None,
) -> ModelVersion:
    dataset_record = await repository.get_ranking_dataset(ranking_dataset_version_id)
    if (
        dataset_record is None
        or dataset_record.status is not TrainingStatus.COMPLETED
        or not dataset_record.artifact_path
    ):
        raise ValueError("completed ranking dataset artifact is required")
    dataset, dataset_manifest = load_ranking_dataset(Path(dataset_record.artifact_path))
    if dataset_manifest["manifest_checksum"] != dataset_record.artifact_checksum:
        raise ArtifactError("ranking dataset checksum does not match registry")
    resolved_code = str(code_version or os.getenv("NUDGEIQ_CODE_VERSION", "unknown"))
    version = ranker_version_id(
        ranking_dataset_version_id,
        dataset.retrieval_configuration_id,
        dataset.feature_set_version,
        configuration,
        resolved_code,
    )
    existing = await repository.get_model(version)
    if existing is not None:
        if existing.training_status is TrainingStatus.COMPLETED:
            return existing
        raise FileExistsError(f"ranker version already exists with {existing.training_status}")
    train_rows = dataset.rows_for("train")
    record = ModelVersion(
        model_version_id=version,
        model_name="lambdamart",
        model_type="learning_to_rank",
        algorithm="lightgbm_lambdarank",
        dataset_version_id=dataset.dataset_version_id,
        split_configuration={
            "fit": "ranking_train",
            "selection": "validation",
            "test_access": False,
        },
        artifact_path=None,
        artifact_checksum=None,
        configuration={
            "model": asdict(configuration),
            "ranking_dataset_version_id": ranking_dataset_version_id,
            "retrieval_configuration_id": dataset.retrieval_configuration_id,
            "feature_set_version": dataset.feature_set_version,
            "feature_order": list(dataset.feature_order),
            "scores_are_probabilities": False,
        },
        training_started_at=datetime.now(UTC),
        training_status=TrainingStatus.PENDING,
        training_event_count=len(train_rows),
        training_user_count=len({row.user_id for row in train_rows}),
        training_item_count=len({row.item_id for row in train_rows}),
        schema_version="ranking-model-v1",
        code_version=resolved_code,
    )
    await repository.create_model(record)
    await repository.commit()
    destination = artifact_root / version
    try:
        await repository.mark_model(record, TrainingStatus.RUNNING)
        await repository.commit()
        began = time.perf_counter()
        model = LambdaMARTRanker(configuration).fit(train_rows)
        model.model_version = version
        training_seconds = time.perf_counter() - began
        manifest = model.save(
            str(destination),
            {
                "dataset_version_id": dataset.dataset_version_id,
                "ranking_dataset_version_id": ranking_dataset_version_id,
                "retrieval_configuration_id": dataset.retrieval_configuration_id,
                "feature_set_version": dataset.feature_set_version,
                "feature_order": list(dataset.feature_order),
                "configuration": asdict(configuration),
                "training_groups": len({row.query_id for row in train_rows}),
                "training_rows": len(train_rows),
                "training_seconds": training_seconds,
                "schema_version": "ranking-model-v1",
                "code_version": resolved_code,
                "score_semantics": "relative ranking score; not a probability",
            },
        )
        restored, verified = load_model(destination, LambdaMARTRanker)
        if verified["manifest_checksum"] != manifest["manifest_checksum"]:
            raise ArtifactError("ranker artifact checksum verification failed")
        original = model.predict(train_rows)
        reloaded = restored.predict(train_rows)
        if not np.array_equal(original, reloaded):
            raise ArtifactError("ranker predictions changed after artifact reload")
        await repository.mark_model(
            record,
            TrainingStatus.COMPLETED,
            artifact_path=str(destination),
            artifact_checksum=str(manifest["manifest_checksum"]),
        )
        await repository.commit()
        return record
    except Exception as error:
        await repository.rollback()
        await repository.mark_model(record, TrainingStatus.FAILED, error_message=str(error)[:2000])
        await repository.commit()
        raise


def _evaluation_rows(
    report: dict[str, Any],
    record: ModelVersion,
    configuration: dict[str, Any],
) -> list[EvaluationResult]:
    results: list[EvaluationResult] = []
    groups = int(report["groups"])
    metrics: list[tuple[str, int | None, float, str, int]] = []
    for name, value in report["comparisons"]["lambdamart"].items():
        metric_name, _, suffix = name.rpartition("@")
        metrics.append((metric_name or name, int(suffix) if suffix else None, value, "all", groups))
    for segment, payload in report["segments"].items():
        for name, value in payload["metrics"].items():
            metric_name, _, suffix = name.rpartition("@")
            metrics.append(
                (
                    metric_name or name,
                    int(suffix) if suffix else None,
                    value,
                    segment,
                    payload["sample_size"],
                )
            )
    for name, k, value, segment, sample_size in metrics:
        digest = sha256(
            repr((record.model_version_id, "validation", name, k, segment, configuration)).encode()
        ).hexdigest()[:28]
        results.append(
            EvaluationResult(
                evaluation_id="eval-" + digest,
                model_version_id=record.model_version_id,
                dataset_version_id=record.dataset_version_id,
                evaluated_split="validation",
                metric_name=name,
                metric_k=k,
                metric_value=value,
                user_segment=segment,
                sample_size=sample_size,
                evaluation_configuration=configuration,
            )
        )
    return results


async def evaluate_ranker(
    repository: RecommendationRepository,
    *,
    model_version_id: str,
    evaluated_split: str,
    output_root: Path,
    low_history_threshold: int = 5,
) -> dict[str, Any]:
    if evaluated_split != "validation":
        raise ValueError(
            "Milestone 5 model selection evaluation is validation-only; test is locked"
        )
    record = await repository.get_model(model_version_id)
    if (
        record is None
        or record.model_type != "learning_to_rank"
        or record.training_status is not TrainingStatus.COMPLETED
        or not record.artifact_path
    ):
        raise ValueError("completed LambdaMART model artifact is required")
    ranking_version = record.configuration["ranking_dataset_version_id"]
    dataset_record = await repository.get_ranking_dataset(ranking_version)
    if dataset_record is None or not dataset_record.artifact_path:
        raise ValueError("ranker ranking dataset is unavailable")
    dataset, dataset_manifest = load_ranking_dataset(Path(dataset_record.artifact_path))
    if dataset_manifest["manifest_checksum"] != dataset_record.artifact_checksum:
        raise ArtifactError("ranking dataset registry checksum mismatch")
    model, manifest = load_model(record.artifact_path, LambdaMARTRanker)
    if manifest["manifest_checksum"] != record.artifact_checksum:
        raise ArtifactError("ranker artifact registry checksum mismatch")
    rows = dataset.rows_for("validation")
    began = time.perf_counter()
    predictions = model.predict(rows)
    report = evaluate_rankings(rows, predictions, low_history_threshold=low_history_threshold)
    evaluation_seconds = time.perf_counter() - began
    artifact_size = sum(
        path.stat().st_size for path in Path(record.artifact_path).rglob("*") if path.is_file()
    )
    report.update(
        {
            "label": dataset_record.summary["label"],
            "model_version_id": model_version_id,
            "dataset_version_id": record.dataset_version_id,
            "ranking_dataset_version_id": ranking_version,
            "retrieval_configuration_id": dataset.retrieval_configuration_id,
            "feature_set_version": dataset.feature_set_version,
            "evaluated_split": "validation",
            "evaluation_seconds": evaluation_seconds,
            "prediction_rows_per_second": (
                len(rows) / evaluation_seconds if evaluation_seconds else 0.0
            ),
            "model_artifact_size_bytes": artifact_size,
            "feature_importance": model.feature_importance(),
            "score_semantics": "relative ranking score; not a probability",
            "candidate_recall_before_ranking": (
                dataset_record.summary["validation"].get("positive_rows", 0)
                / max(1, dataset_record.summary["validation"].get("future_positive_items", 0))
            ),
        }
    )
    validation_summary = dataset_record.summary["validation"]
    long_tail_report = cast(dict[str, dict[str, Any]], report["long_tail"])
    for band in ("head", "mid_tail", "long_tail"):
        future_count = validation_summary.get(f"future_positive_band:{band}", 0)
        recovered_count = validation_summary.get(f"recovered_positive_band:{band}", 0)
        long_tail_report[band].update(
            {
                "future_positive_sample_size": future_count,
                "retrieved_positive_sample_size": recovered_count,
                "candidate_recall_before_ranking": (
                    recovered_count / future_count if future_count else 0.0
                ),
            }
        )
    configuration = {
        "ks": [5, 10, 20],
        "evaluated_split": "validation",
        "eligibility": dataset.configuration.as_dict()["eligibility"],
        "relevance_mode": dataset.configuration.relevance_mode,
        "label_horizon_hours": dataset.configuration.label_horizon_hours,
        "retrieval_configuration_id": dataset.retrieval_configuration_id,
        "ranking_dataset_version_id": ranking_version,
        "test_access": False,
        "segment_thresholds": {
            "cold": 0,
            "low_history_below": low_history_threshold,
            "warm_at_least": low_history_threshold,
        },
    }
    results = _evaluation_rows(report, record, configuration)
    await repository.add_evaluation_results(results)
    destination = output_root / model_version_id / "validation"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    comparison = cast(dict[str, dict[str, float]], report["comparisons"])
    lines = [
        "# Two-stage validation evaluation",
        "",
        str(dataset_record.summary["label"]).capitalize() + ".",
        "",
        "| Ordering | NDCG@10 | Recall@20 |",
        "|---|---:|---:|",
    ]
    for name, values in comparison.items():
        lines.append(f"| {name} | {values['ndcg@10']:.6f} | {values['recall@20']:.6f} |")
    (destination / "report.md").write_text("\n".join(lines) + "\n")
    files = {name: sha256_file(destination / name) for name in ("metrics.json", "report.md")}
    (destination / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "ranking-evaluation-v1",
                "model_version_id": model_version_id,
                "evaluated_split": "validation",
                "files": files,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    await repository.commit()
    return report


def select_ranker_trial(trials: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [trial for trial in trials if trial["status"] == "completed"]
    if not completed:
        raise ValueError("no ranker tuning trial completed")
    return min(
        completed,
        key=lambda trial: (
            -trial["metrics"]["ndcg@10"],
            -trial["metrics"]["recall@20"],
            -trial["metrics"]["mrr@20"],
            trial["configuration"]["num_leaves"],
            trial["trial_id"],
        ),
    )


async def tune_ranker(
    repository: RecommendationRepository,
    *,
    ranking_dataset_version_id: str,
    configurations: list[RankerConfiguration],
    artifact_root: Path,
    model_artifact_root: Path,
) -> dict[str, Any]:
    if not configurations or len(configurations) > 12:
        raise ValueError("ranker tuning requires between 1 and 12 approved configurations")
    dataset_record = await repository.get_ranking_dataset(ranking_dataset_version_id)
    if dataset_record is None or not dataset_record.artifact_path:
        raise ValueError("ranking dataset is unavailable")
    dataset, _ = load_ranking_dataset(Path(dataset_record.artifact_path))
    payload = [asdict(configuration) for configuration in configurations]
    run_id = (
        "ranker-tuning-"
        + sha256(
            json.dumps(
                {
                    "schema": "ranker-tuning-v2",
                    "ranking_dataset": ranking_dataset_version_id,
                    "retrieval_configuration": dataset.retrieval_configuration_id,
                    "feature_set": dataset.feature_set_version,
                    "trials": payload,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()[:20]
    )
    existing = await repository.get_analysis_run(run_id)
    if existing is not None and existing.status is TrainingStatus.COMPLETED and existing.summary:
        return existing.summary
    if existing is not None:
        raise FileExistsError(f"ranker tuning run exists with {existing.status}")
    destination = artifact_root / run_id
    destination.mkdir(parents=True, exist_ok=False)
    run = AnalysisRun(
        run_id=run_id,
        run_type="ranker_tuning",
        dataset_version_id=dataset.dataset_version_id,
        evaluated_split="validation",
        status=TrainingStatus.RUNNING,
        configuration={
            "ranking_dataset_version_id": ranking_dataset_version_id,
            "trials": payload,
            "maximum_trials": 12,
            "test_access": False,
        },
        summary=None,
        artifact_path=str(destination),
        artifact_checksum=None,
    )
    await repository.create_analysis_run(run)
    await repository.commit()
    trials: list[dict[str, Any]] = []
    try:
        train_rows = dataset.rows_for("train")
        validation_rows = dataset.rows_for("validation")
        for configuration in configurations:
            trial_id = (
                "trial-"
                + sha256(
                    json.dumps(
                        {
                            "ranking_dataset_version_id": ranking_dataset_version_id,
                            "configuration": asdict(configuration),
                        },
                        sort_keys=True,
                    ).encode()
                ).hexdigest()[:16]
            )
            began = time.perf_counter()
            try:
                model = LambdaMARTRanker(configuration).fit(train_rows)
                training_seconds = time.perf_counter() - began
                evaluation_began = time.perf_counter()
                report = evaluate_rankings(validation_rows, model.predict(validation_rows))
                trials.append(
                    {
                        "trial_id": trial_id,
                        "ranking_dataset_version_id": ranking_dataset_version_id,
                        "dataset_version_id": dataset.dataset_version_id,
                        "retrieval_configuration_id": dataset.retrieval_configuration_id,
                        "feature_set_version": dataset.feature_set_version,
                        "evaluated_split": "validation",
                        "configuration": asdict(configuration),
                        "metrics": cast(dict[str, dict[str, float]], report["comparisons"])[
                            "lambdamart"
                        ],
                        "training_seconds": training_seconds,
                        "evaluation_seconds": time.perf_counter() - evaluation_began,
                        "status": "completed",
                        "failure_reason": None,
                    }
                )
            except Exception as error:
                trials.append(
                    {
                        "trial_id": trial_id,
                        "ranking_dataset_version_id": ranking_dataset_version_id,
                        "dataset_version_id": dataset.dataset_version_id,
                        "retrieval_configuration_id": dataset.retrieval_configuration_id,
                        "feature_set_version": dataset.feature_set_version,
                        "evaluated_split": "validation",
                        "configuration": asdict(configuration),
                        "metrics": {},
                        "training_seconds": time.perf_counter() - began,
                        "evaluation_seconds": 0.0,
                        "status": "failed",
                        "failure_reason": str(error)[:1000],
                    }
                )
        selected = select_ranker_trial(trials)
        selected_record = await train_ranker(
            repository,
            ranking_dataset_version_id=ranking_dataset_version_id,
            configuration=RankerConfiguration(**selected["configuration"]),
            artifact_root=model_artifact_root,
        )
        summary = {
            "run_id": run_id,
            "label": f"validation-only; {dataset_record.summary['label']}",
            "ranking_dataset_version_id": ranking_dataset_version_id,
            "dataset_version_id": dataset.dataset_version_id,
            "retrieval_configuration_id": dataset.retrieval_configuration_id,
            "feature_set_version": dataset.feature_set_version,
            "primary_metric": "validation NDCG@10",
            "selection_rules": [
                "highest NDCG@10",
                "highest Recall@20",
                "highest MRR@20",
                "smaller num_leaves",
                "lexical trial ID",
            ],
            "trials": trials,
            "selected_trial_id": selected["trial_id"],
            "selected_model_version_id": selected_record.model_version_id,
            "total_training_seconds": sum(trial["training_seconds"] for trial in trials),
            "total_evaluation_seconds": sum(trial["evaluation_seconds"] for trial in trials),
            "selected_model_artifact_size_bytes": (
                sum(
                    path.stat().st_size
                    for path in Path(selected_record.artifact_path).rglob("*")
                    if path.is_file()
                )
                if selected_record.artifact_path
                else 0
            ),
            "test_access": False,
        }
        (destination / "trials.json").write_text(
            json.dumps(trials, indent=2, sort_keys=True) + "\n"
        )
        (destination / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        files = {name: sha256_file(destination / name) for name in ("trials.json", "summary.json")}
        (destination / "manifest.json").write_text(
            json.dumps(
                {"schema": "ranker-tuning-v2", "run_id": run_id, "files": files},
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        run.status = TrainingStatus.COMPLETED
        run.summary = summary
        run.artifact_checksum = sha256_file(destination / "manifest.json")
        await repository.commit()
        return summary
    except Exception as error:
        await repository.rollback()
        run.status = TrainingStatus.FAILED
        run.error_message = str(error)[:2000]
        await repository.commit()
        raise

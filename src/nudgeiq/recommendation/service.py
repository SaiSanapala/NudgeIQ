"""Production orchestration for the intentionally simple offline baselines."""

import json
import os
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from nudgeiq.models.data import SplitName
from nudgeiq.models.recommendation import EvaluationResult, ModelVersion, TrainingStatus
from nudgeiq.recommendation.artifacts import load_model
from nudgeiq.recommendation.evaluator import evaluate_at_k, user_segments
from nudgeiq.recommendation.item_cf import ItemCFRecommender
from nudgeiq.recommendation.popularity import CategoryPopularityRecommender, PopularityRecommender
from nudgeiq.recommendation.schemas import EligibilityPolicy
from nudgeiq.repositories.recommendation import RecommendationRepository

ModelKind = Literal["popularity", "category_popularity", "item_cf"]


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


def _model(kind: ModelKind, configuration: dict[str, Any]) -> Any:
    if kind == "popularity":
        return PopularityRecommender(**configuration)
    if kind == "category_popularity":
        return CategoryPopularityRecommender(**configuration)
    return ItemCFRecommender(**configuration)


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
        model_type="baseline",
        algorithm=kind,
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
        model = _model(kind, configuration).fit(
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

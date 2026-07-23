"""Experiment lifecycle, sticky assignment, serving, events, attribution, and analysis."""

import json
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from nudgeiq.experiments.analysis import (
    binary_metric_comparison,
    conclusion_state,
    evaluate_guardrails,
    sample_ratio_mismatch,
    user_level_variant_metrics,
)
from nudgeiq.experiments.assignment import (
    assignment_bucket,
    evaluate_eligibility,
    validate_status_transition,
    variant_for_bucket,
)
from nudgeiq.experiments.attribution import DEFAULT_ATTRIBUTION_WINDOWS
from nudgeiq.experiments.schemas import ExperimentConfiguration, OnlineEventPayload
from nudgeiq.models.data import EventType, SplitName
from nudgeiq.models.experiments import (
    AttributionResult,
    EventIngestionRejection,
    Experiment,
    ExperimentAnalysis,
    ExperimentAssignment,
    ExperimentStatus,
    ExperimentVariant,
    OnlineEvent,
    PromotionDecision,
    RecommendationImpression,
    RecommendationRequest,
)
from nudgeiq.models.recommendation import TrainingStatus
from nudgeiq.monitoring.prometheus import record_operation
from nudgeiq.monitoring.snapshots import exact_feature_snapshot
from nudgeiq.ranking.features import ranking_features
from nudgeiq.ranking.schemas import RankingRow
from nudgeiq.recommendation.artifacts import ArtifactError, load_model, sha256_file
from nudgeiq.recommendation.schemas import EligibilityPolicy, TrainingEvent
from nudgeiq.repositories.experiments import ExperimentRepository
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.retrieval.analysis import popularity_bands
from nudgeiq.retrieval.service import load_generator
from nudgeiq.uplift.policy import incremental_profit_scores
from nudgeiq.uplift.schemas import PromotionConfiguration, UpliftRow
from nudgeiq.uplift.simulation import _features as uplift_features


def _identifier(prefix: str, payload: object, length: int = 20) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    return f"{prefix}-{sha256(encoded).hexdigest()[:length]}"


def experiment_id(configuration: ExperimentConfiguration) -> str:
    payload = configuration.model_dump(mode="json", exclude={"experiment_id"})
    return configuration.experiment_id or _identifier("experiment", payload)


async def create_experiment(
    repository: ExperimentRepository,
    recommendation_repository: RecommendationRepository,
    configuration: ExperimentConfiguration,
) -> Experiment:
    identifier = experiment_id(configuration)
    existing = await repository.get_experiment(identifier)
    if existing is not None:
        if existing.configuration != configuration.model_dump(
            mode="json", exclude={"experiment_id", "variants"}
        ):
            raise ValueError("experiment ID already exists with different immutable configuration")
        return existing
    dataset_versions: set[str] = set()
    variants: list[ExperimentVariant] = []
    for order, item in enumerate(configuration.variants):
        if item.retrieval_configuration_id:
            retrieval = await recommendation_repository.get_retrieval_configuration(
                item.retrieval_configuration_id
            )
            if not retrieval or retrieval.status is not TrainingStatus.COMPLETED:
                raise ValueError(f"completed retrieval configuration required for {item.name}")
            dataset_versions.add(retrieval.dataset_version_id)
        for model_version in (item.ranking_model_version_id, item.uplift_model_version_id):
            if model_version:
                model = await recommendation_repository.get_model(model_version)
                if not model or model.training_status is not TrainingStatus.COMPLETED:
                    raise ValueError(f"completed model required: {model_version}")
                dataset_versions.add(model.dataset_version_id)
        if item.targeting_policy_version_id:
            policy = await recommendation_repository.get_targeting_policy(
                item.targeting_policy_version_id
            )
            if not policy or policy.status is not TrainingStatus.COMPLETED:
                raise ValueError(f"completed targeting policy required for {item.name}")
            if item.uplift_model_version_id != policy.model_version_id:
                raise ValueError("targeting policy and uplift model versions do not match")
            dataset_versions.add(policy.dataset_version_id)
        variants.append(
            ExperimentVariant(
                variant_id=_identifier("variant", [identifier, item.name]),
                experiment_id=identifier,
                name=item.name,
                description=item.description,
                allocation_basis_points=item.allocation_basis_points,
                is_control=item.is_control,
                retrieval_configuration_id=item.retrieval_configuration_id,
                ranking_model_version_id=item.ranking_model_version_id,
                uplift_model_version_id=item.uplift_model_version_id,
                targeting_policy_version_id=item.targeting_policy_version_id,
                promotion_enabled=item.promotion_enabled,
                configuration={"order": order, **item.configuration},
            )
        )
    if len(dataset_versions) > 1:
        raise ValueError("experiment variants cannot mix dataset versions")
    record = Experiment(
        experiment_id=identifier,
        name=configuration.name,
        description=configuration.description,
        hypothesis=configuration.hypothesis,
        unit_of_randomization=configuration.unit_of_randomization,
        assignment_salt=configuration.assignment_salt,
        exclusion_group=configuration.exclusion_group,
        priority=configuration.priority,
        primary_metric=configuration.primary_metric,
        secondary_metrics=configuration.secondary_metrics,
        guardrails=configuration.guardrails,
        eligibility_rules=configuration.eligibility_rules,
        attribution_configuration=configuration.attribution_configuration,
        configuration=configuration.model_dump(mode="json", exclude={"experiment_id", "variants"}),
        source=configuration.source,
        metadata_=configuration.metadata,
        status=ExperimentStatus.DRAFT,
        start_at=configuration.start_at,
        end_at=configuration.end_at,
    )
    await repository.add_experiment(record, variants)
    await repository.commit()
    return record


async def validate_experiment_artifacts(
    repository: ExperimentRepository,
    recommendation_repository: RecommendationRepository,
    identifier: str,
) -> dict[str, Any]:
    experiment = await repository.get_experiment(identifier)
    if experiment is None:
        raise ValueError("experiment not found")
    variants = await repository.variants(identifier)
    if sum(item.allocation_basis_points for item in variants) != 10_000:
        raise ValueError("persisted variant allocations do not total 10000")
    if sum(item.is_control for item in variants) != 1:
        raise ValueError("persisted experiment does not have exactly one control")
    checked: list[str] = []
    for variant in variants:
        if not variant.retrieval_configuration_id:
            raise ValueError(f"variant {variant.name} has no retrieval configuration")
        retrieval = await recommendation_repository.get_retrieval_configuration(
            variant.retrieval_configuration_id
        )
        if not retrieval or retrieval.status is not TrainingStatus.COMPLETED:
            raise ValueError(f"retrieval configuration is unavailable for {variant.name}")
        for source_version in retrieval.source_model_versions.values():
            model = await recommendation_repository.get_model(source_version)
            if not model or not model.artifact_path:
                raise ValueError(f"source model is unavailable: {source_version}")
            _, manifest = load_model(model.artifact_path)
            if manifest["manifest_checksum"] != model.artifact_checksum:
                raise ArtifactError(f"source model registry checksum mismatch: {source_version}")
            checked.append(source_version)
        for model_version in (variant.ranking_model_version_id, variant.uplift_model_version_id):
            if not model_version:
                continue
            model = await recommendation_repository.get_model(model_version)
            if not model or not model.artifact_path:
                raise ValueError(f"model artifact is unavailable: {model_version}")
            _, manifest = load_model(model.artifact_path)
            if manifest["manifest_checksum"] != model.artifact_checksum:
                raise ArtifactError(f"model registry checksum mismatch: {model_version}")
            if model.dataset_version_id != retrieval.dataset_version_id:
                raise ValueError("variant model and retrieval dataset versions differ")
            checked.append(model_version)
        if variant.targeting_policy_version_id:
            policy = await recommendation_repository.get_targeting_policy(
                variant.targeting_policy_version_id
            )
            if not policy or not policy.artifact_path:
                raise ValueError("targeting policy artifact is unavailable")
            manifest_path = Path(policy.artifact_path) / "manifest.json"
            if (
                not manifest_path.is_file()
                or sha256_file(manifest_path) != policy.artifact_checksum
            ):
                raise ArtifactError("targeting policy registry checksum mismatch")
            checked.append(policy.targeting_policy_version_id)
    return {"valid": True, "artifact_versions": sorted(checked), "variant_count": len(variants)}


async def transition_experiment(
    repository: ExperimentRepository,
    recommendation_repository: RecommendationRepository,
    identifier: str,
    target: ExperimentStatus,
) -> Experiment:
    experiment = await repository.get_experiment(identifier)
    if experiment is None:
        raise ValueError("experiment not found")
    validate_status_transition(experiment.status, target)
    if target is ExperimentStatus.ACTIVE:
        await validate_experiment_artifacts(repository, recommendation_repository, identifier)
    experiment.status = target
    await repository.commit()
    await repository.session.refresh(experiment)
    return experiment


async def assign_user(
    repository: ExperimentRepository,
    experiment_id_value: str,
    user_id: str,
    *,
    environment: str = "development",
    source: str = "online",
) -> ExperimentAssignment:
    existing = await repository.get_assignment(experiment_id_value, user_id)
    if existing is not None:
        return existing
    experiment = await repository.get_experiment(experiment_id_value)
    if experiment is None or experiment.status is not ExperimentStatus.ACTIVE:
        raise ValueError("an active experiment is required")
    facts = await repository.user_facts(user_id)
    if facts is None:
        raise LookupError("user not found")
    facts["environment"] = environment
    eligibility = evaluate_eligibility(experiment.eligibility_rules, facts)
    if not eligibility.eligible:
        raise PermissionError("ineligible: " + ",".join(eligibility.reasons))
    if experiment.exclusion_group:
        conflicting = await repository.active_exclusion_assignment(
            experiment.exclusion_group, user_id, experiment.experiment_id
        )
        if conflicting:
            raise PermissionError(
                f"mutual_exclusion:{experiment.exclusion_group}:{conflicting.experiment_id}"
            )
    variants = await repository.variants(experiment.experiment_id)
    bucket = assignment_bucket(experiment.experiment_id, user_id, experiment.assignment_salt)
    selected = variant_for_bucket(
        bucket, [(item.variant_id, item.allocation_basis_points) for item in variants]
    )
    assignment = ExperimentAssignment(
        assignment_id=_identifier("assignment", [experiment.experiment_id, user_id]),
        experiment_id=experiment.experiment_id,
        variant_id=selected,
        user_id=user_id,
        bucket=bucket,
        eligibility_snapshot={
            "eligible": True,
            "reasons": [],
            "facts": eligibility.facts,
            "rules": experiment.eligibility_rules,
        },
        assignment_version="sha256-bucket-v1",
        source=source,
        metadata_={},
    )
    try:
        await repository.add_assignment(assignment)
        await repository.commit()
        return assignment
    except Exception:
        await repository.rollback()
        concurrent = await repository.get_assignment(experiment.experiment_id, user_id)
        if concurrent is not None:
            return concurrent
        raise


async def resolve_active_experiment(
    repository: ExperimentRepository,
    user_id: str,
    *,
    environment: str,
    at: datetime | None = None,
) -> str:
    """Resolve by priority/ID after eligibility and exclusion checks."""
    facts = await repository.user_facts(user_id)
    if facts is None:
        raise LookupError("user not found")
    facts["environment"] = environment
    rejected: list[str] = []
    for experiment in await repository.list_active_experiments(at or datetime.now(UTC)):
        eligibility = evaluate_eligibility(experiment.eligibility_rules, facts)
        if not eligibility.eligible:
            rejected.extend(eligibility.reasons)
            continue
        if experiment.exclusion_group:
            conflicting = await repository.active_exclusion_assignment(
                experiment.exclusion_group, user_id, experiment.experiment_id
            )
            if conflicting:
                rejected.append(f"mutual_exclusion:{experiment.exclusion_group}")
                continue
        return experiment.experiment_id
    reason = ",".join(sorted(set(rejected))) or "no_active_experiment"
    raise PermissionError(reason)


@dataclass(frozen=True)
class ServedRecommendation:
    item_id: str
    rank: int
    score: float
    provenance: dict[str, Any]


@dataclass(frozen=True)
class ServingResult:
    request_id: str
    user_id: str
    experiment_id: str | None
    variant_id: str | None
    assignment_id: str | None
    retrieval_configuration_id: str
    ranking_model_version_id: str | None
    uplift_model_version_id: str | None
    targeting_policy_version_id: str | None
    recommendations: tuple[ServedRecommendation, ...]
    promotion: dict[str, Any]
    generated_at: datetime
    latency_ms: float
    cache_status: str
    fallback_reason: str | None
    feature_snapshots: tuple[dict[str, Any], ...]
    candidate_evidence: tuple[dict[str, Any], ...]


async def _promotion_decision(
    recommendation_repository: RecommendationRepository,
    variant: ExperimentVariant,
    user_id: str,
    request_id: str,
    top_item_id: str | None,
    history: list[TrainingEvent],
    now: datetime,
) -> tuple[PromotionDecision | None, dict[str, Any] | None]:
    if not variant.promotion_enabled:
        return None, None
    if not variant.uplift_model_version_id or not variant.targeting_policy_version_id:
        raise ValueError("promotion variant is missing required versions")
    model_record = await recommendation_repository.get_model(variant.uplift_model_version_id)
    policy_record = await recommendation_repository.get_targeting_policy(
        variant.targeting_policy_version_id
    )
    if (
        not model_record
        or not model_record.artifact_path
        or not policy_record
        or not policy_record.artifact_path
    ):
        raise ValueError("promotion artifacts are unavailable")
    model: Any
    model, manifest = load_model(model_record.artifact_path)
    if manifest["manifest_checksum"] != model_record.artifact_checksum:
        raise ArtifactError("uplift model registry checksum mismatch")
    policy_path = Path(policy_record.artifact_path) / "policy.json"
    manifest_path = Path(policy_record.artifact_path) / "manifest.json"
    if not policy_path.is_file() or sha256_file(manifest_path) != policy_record.artifact_checksum:
        raise ArtifactError("targeting policy registry checksum mismatch")
    policy_payload = json.loads(policy_path.read_text())
    item_id = top_item_id or (history[-1].item_id if history else "unknown")
    context_event = TrainingEvent(
        event_id=f"online:{request_id}",
        user_id=user_id,
        item_id=item_id,
        event_type=EventType.VIEW,
        timestamp=now,
        split_name=SplitName.TRAIN,
        category_id=None,
    )
    features = uplift_features(context_event, history)
    row = UpliftRow(
        request_id,
        user_id,
        item_id,
        now,
        "validation",
        0,
        0,
        features["expected_order_value"],
        0.0,
        0.0,
        0.0,
        0.5,
        features,
    )
    rows = (row,)
    uplift = float(model.predict_uplift(rows)[0])
    treated_probability = float(model.predict_treated(rows)[0])
    promotion = (
        PromotionConfiguration(**policy_payload.get("promotion", {}))
        if policy_payload.get("promotion")
        else PromotionConfiguration()
    )
    profit = float(
        incremental_profit_scores(
            rows, np.asarray([uplift]), np.asarray([treated_probability]), promotion
        )[0]
    )
    expected_incremental_revenue = uplift * row.expected_order_value * promotion.gross_margin_rate
    expected_cost = treated_probability * row.expected_order_value * promotion.discount_percentage
    config = policy_payload["configuration"]
    threshold = float(config.get("profit_threshold", 0.0))
    offered = profit > threshold
    if config.get("maximum_budget") is not None:
        expected_cost = (
            treated_probability * row.expected_order_value * promotion.discount_percentage
        )
        offered = offered and expected_cost <= float(config["maximum_budget"])
    decision = PromotionDecision(
        promotion_decision_id=_identifier("promotion-decision", request_id),
        recommendation_request_id=request_id,
        user_id=user_id,
        experiment_id=variant.experiment_id,
        variant_id=variant.variant_id,
        promotion_id=promotion.promotion_id if offered else None,
        offered=offered,
        reason="expected_incremental_profit_above_threshold"
        if offered
        else "policy_threshold_not_met",
        uplift_model_version_id=variant.uplift_model_version_id,
        targeting_policy_version_id=variant.targeting_policy_version_id,
        estimated_uplift=uplift,
        expected_incremental_revenue=expected_incremental_revenue,
        expected_cost=expected_cost,
        expected_incremental_profit=profit,
        configuration={
            "policy": config,
            "promotion": promotion.as_dict(),
            "synthetic_uplift_model": True,
            "scores_are_estimates_not_causal_proof": True,
        },
        metadata_={},
    )
    snapshot = exact_feature_snapshot(
        request_id=request_id,
        model_version_id=variant.uplift_model_version_id,
        entity_id=item_id,
        feature_set_version=str(
            model_record.configuration.get("feature_set_version", "uplift-features-v1")
        ),
        feature_registry_version=str(
            model_record.configuration.get("feature_set_version", "uplift-features-v1")
        ),
        feature_order=tuple(model.feature_order),
        features=features,
        prediction_timestamp=now,
        source="live",
        schema_version="uplift-feature-snapshot-v1",
    )
    return decision, snapshot


async def serve_recommendations(
    experiment_repository: ExperimentRepository,
    recommendation_repository: RecommendationRepository,
    *,
    experiment_id_value: str,
    user_id: str,
    limit: int,
    environment: str,
    context: dict[str, Any] | None = None,
    idempotency_key: str | None = None,
    event_time: datetime | None = None,
    enroll: bool = True,
    fallback_reason: str | None = None,
) -> ServingResult:
    if not 1 <= limit <= 100:
        raise ValueError("recommendation limit must be between 1 and 100")
    if idempotency_key:
        prior = await experiment_repository.get_request_by_idempotency(idempotency_key)
        if prior:
            if prior.user_id != user_id or prior.requested_limit != limit:
                raise ValueError("idempotency key was already used for a different request")
            impressions = await experiment_repository.impressions_for_request(
                prior.recommendation_request_id
            )
            variant = await experiment_repository.get_variant(prior.variant_id or "")
            decision = await experiment_repository.promotion_for_request(
                prior.recommendation_request_id
            )
            return ServingResult(
                prior.recommendation_request_id,
                user_id,
                prior.experiment_id or "",
                prior.variant_id or "",
                prior.assignment_id or "",
                prior.retrieval_configuration_id or "",
                prior.ranking_model_version_id,
                prior.uplift_model_version_id,
                prior.targeting_policy_version_id,
                tuple(
                    ServedRecommendation(item.item_id, item.rank, item.score, item.provenance)
                    for item in impressions
                ),
                _promotion_payload(decision, variant),
                prior.created_at,
                prior.latency_ms,
                "idempotent_replay",
                prior.fallback_reason,
                (),
                (),
            )
    started = time.perf_counter()
    now = event_time or datetime.now(UTC)
    assignment: ExperimentAssignment | None = None
    if enroll:
        assignment = await assign_user(
            experiment_repository,
            experiment_id_value,
            user_id,
            environment=environment,
            source="replay" if event_time else "online",
        )
        variant = await experiment_repository.get_variant(assignment.variant_id)
    else:
        experiment = await experiment_repository.get_experiment(experiment_id_value)
        if experiment is None or experiment.status is not ExperimentStatus.ACTIVE:
            raise ValueError("an active experiment is required for default retrieval")
        variant = next(
            (
                item
                for item in await experiment_repository.variants(experiment_id_value)
                if item.is_control
            ),
            None,
        )
    if variant is None or not variant.retrieval_configuration_id:
        raise ValueError("assigned variant has no serving configuration")
    retrieval_record, generator = await load_generator(
        recommendation_repository, variant.retrieval_configuration_id
    )
    summary = generator.generate(
        user_id,
        limit,
        EligibilityPolicy(),
        context_id=idempotency_key or f"online:{user_id}:{now.isoformat()}",
    )
    candidates = list(summary.candidates)
    persisted_history = (
        await recommendation_repository.load_training_data(retrieval_record.dataset_version_id)
    ).events
    # Online wall-clock requests naturally occur after TRAIN. Replay uses historical event time,
    # so feature construction must remove later TRAIN events even though the frozen retrieval
    # artifacts are the documented point-in-time approximation.
    history = [event for event in persisted_history if event.timestamp <= now]
    feature_snapshots: list[dict[str, Any]] = []
    scored: list[tuple[Any, float]] = [
        (candidate, sum(candidate.normalized_source_scores.values())) for candidate in candidates
    ]
    if variant.ranking_model_version_id:
        ranker_record = await recommendation_repository.get_model(variant.ranking_model_version_id)
        if not ranker_record or not ranker_record.artifact_path:
            raise ValueError("ranking artifact is unavailable")
        ranker: Any
        ranker, manifest = load_model(ranker_record.artifact_path)
        if manifest["manifest_checksum"] != ranker_record.artifact_checksum:
            raise ArtifactError("ranking model registry checksum mismatch")
        rows = [
            RankingRow(
                query_id=f"online:{user_id}:{now.isoformat()}",
                user_id=user_id,
                item_id=candidate.item_id,
                split_name="validation",
                prediction_timestamp=now,
                label_window_start=now,
                label_window_end=now + timedelta(days=7),
                label=0,
                features=ranking_features(history, candidate, now),
                retrieval_sources=candidate.retrieval_sources,
                source_model_versions=candidate.model_versions,
            )
            for candidate in candidates
        ]
        feature_set_version = str(
            ranker_record.configuration.get("feature_set_version", "ranking-features-v1")
        )
        feature_registry_version = str(
            manifest.get("feature_registry_version", feature_set_version)
        )
        feature_snapshots.extend(
            exact_feature_snapshot(
                request_id="pending",
                model_version_id=variant.ranking_model_version_id,
                entity_id=row.item_id,
                feature_set_version=feature_set_version,
                feature_registry_version=feature_registry_version,
                feature_order=tuple(ranker.feature_order),
                features=row.features,
                prediction_timestamp=now,
                source="replay" if event_time else "live",
                schema_version="ranking-feature-snapshot-v1",
            )
            for row in rows
        )
        scores = ranker.predict(rows)
        scored = list(zip(candidates, (float(value) for value in scores), strict=True))
    scored.sort(key=lambda item: (-item[1], item[0].item_id))
    request_id = _identifier("request", idempotency_key) if idempotency_key else str(uuid4())
    for payload in feature_snapshots:
        payload["recommendation_request_id"] = request_id
        checksum_payload = {
            key: value for key, value in payload.items() if key != "snapshot_checksum"
        }
        payload["snapshot_checksum"] = sha256(
            json.dumps(
                checksum_payload,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode()
        ).hexdigest()
    recommendations = tuple(
        ServedRecommendation(
            candidate.item_id,
            rank,
            score,
            {
                "retrieval_sources": list(candidate.retrieval_sources),
                "source_scores": candidate.source_scores,
                "source_ranks": candidate.source_ranks,
                "normalized_source_scores": candidate.normalized_source_scores,
                "source_model_versions": candidate.model_versions,
                "fallback": any(
                    value == "global_popularity_fallback"
                    for value in candidate.source_retrieval_types.values()
                ),
                "ranking_score_is_probability": False,
            },
        )
        for rank, (candidate, score) in enumerate(scored[:limit], start=1)
    )
    decision, uplift_snapshot = await _promotion_decision(
        recommendation_repository,
        variant,
        user_id,
        request_id,
        recommendations[0].item_id if recommendations else None,
        history,
        now,
    )
    if uplift_snapshot:
        feature_snapshots.append(uplift_snapshot)
    latency_ms = (time.perf_counter() - started) * 1000
    resolved_fallback_reason = fallback_reason or (
        None if recommendations else "empty_candidate_pool"
    )
    request = RecommendationRequest(
        recommendation_request_id=request_id,
        idempotency_key=idempotency_key,
        user_id=user_id,
        experiment_id=experiment_id_value if enroll else None,
        variant_id=variant.variant_id if enroll else None,
        assignment_id=assignment.assignment_id if assignment else None,
        retrieval_configuration_id=variant.retrieval_configuration_id,
        ranking_model_version_id=variant.ranking_model_version_id,
        uplift_model_version_id=variant.uplift_model_version_id,
        targeting_policy_version_id=variant.targeting_policy_version_id,
        session_id=(context or {}).get("session_id"),
        requested_limit=limit,
        candidate_count=len(candidates),
        returned_count=len(recommendations),
        context=context or {},
        fallback_reason=resolved_fallback_reason,
        cache_status="miss",
        latency_ms=latency_ms,
        status="completed",
        error_code=None,
        created_at=now,
    )
    impressions = [
        RecommendationImpression(
            impression_id=_identifier("impression", [request_id, item.item_id]),
            recommendation_request_id=request_id,
            user_id=user_id,
            item_id=item.item_id,
            rank=item.rank,
            score=item.score,
            experiment_id=experiment_id_value if enroll else None,
            variant_id=variant.variant_id if enroll else None,
            model_version_id=variant.ranking_model_version_id,
            retrieval_sources=item.provenance["retrieval_sources"],
            source_scores=item.provenance["source_scores"],
            source_ranks=item.provenance["source_ranks"],
            provenance=item.provenance,
            metadata_={},
            displayed_at=now,
        )
        for item in recommendations
    ]
    bands = popularity_bands(dict(Counter(event.item_id for event in persisted_history)))
    profile_version = f"train-popularity:{retrieval_record.dataset_version_id}"
    candidate_evidence = tuple(
        {
            "recommendation_request_id": request_id,
            "user_id": user_id,
            "item_id": candidate.item_id,
            "candidate_rank": rank,
            "retrieval_sources": list(candidate.retrieval_sources),
            "source_ranks": candidate.source_ranks,
            "source_scores": candidate.source_scores,
            "source_model_versions": candidate.model_versions,
            "retrieval_configuration_id": variant.retrieval_configuration_id,
            "eligible": True,
            "popularity_profile_version": profile_version,
            "popularity_band": bands.get(candidate.item_id, "long_tail"),
            "generated_at": candidate.generated_at,
        }
        for rank, candidate in enumerate(candidates, start=1)
    )
    try:
        await experiment_repository.add_serving_records(request, impressions, decision)
        await experiment_repository.commit()
    except Exception:
        await experiment_repository.rollback()
        raise
    record_operation("recommendation_request")
    record_operation("impression_write", "completed")
    if decision:
        record_operation("promotion_decision", "offered" if decision.offered else "not_offered")
    return ServingResult(
        request_id,
        user_id,
        experiment_id_value if enroll else None,
        variant.variant_id if enroll else None,
        assignment.assignment_id if assignment else None,
        variant.retrieval_configuration_id,
        variant.ranking_model_version_id,
        variant.uplift_model_version_id,
        variant.targeting_policy_version_id,
        recommendations,
        _promotion_payload(decision, variant),
        now,
        latency_ms,
        "miss",
        resolved_fallback_reason,
        tuple(feature_snapshots),
        candidate_evidence,
    )


def _promotion_payload(
    decision: PromotionDecision | None, variant: ExperimentVariant | None
) -> dict[str, Any]:
    if decision is None:
        return {
            "enabled": bool(variant and variant.promotion_enabled),
            "offered": False,
            "reason": "variant_has_no_promotion",
        }
    return {
        "enabled": True,
        "offered": decision.offered,
        "promotion_decision_id": decision.promotion_decision_id,
        "promotion_id": decision.promotion_id,
        "reason": decision.reason,
        "uplift_model_version_id": decision.uplift_model_version_id,
        "targeting_policy_version_id": decision.targeting_policy_version_id,
        "estimated_uplift": decision.estimated_uplift,
        "expected_incremental_revenue": decision.expected_incremental_revenue,
        "expected_cost": decision.expected_cost,
        "expected_incremental_profit": decision.expected_incremental_profit,
        "scores_are_probabilities": False,
    }


async def ingest_event(
    repository: ExperimentRepository,
    payload: OnlineEventPayload,
    *,
    future_tolerance_seconds: int = 300,
    now: datetime | None = None,
    replay_run_id: str | None = None,
) -> tuple[OnlineEvent, AttributionResult | None, bool]:
    existing = await repository.get_event(payload.event_id)
    if existing is not None:
        return (
            existing,
            await repository.get_attribution(payload.event_id, payload.event_type),
            True,
        )
    current = now or datetime.now(UTC)
    try:
        if payload.timestamp > current + timedelta(seconds=future_tolerance_seconds):
            raise ValueError("event timestamp exceeds future tolerance")
        request = (
            await repository.get_request(payload.recommendation_request_id)
            if payload.recommendation_request_id
            else None
        )
        if payload.recommendation_request_id and request is None:
            raise ValueError("linked recommendation request does not exist")
        if request:
            if payload.user_id != request.user_id:
                raise ValueError("event user does not match recommendation request")
            if payload.experiment_id and payload.experiment_id != request.experiment_id:
                raise ValueError("event experiment does not match persisted assignment")
            if payload.variant_id and payload.variant_id != request.variant_id:
                raise ValueError("event variant does not match persisted assignment")
        if payload.impression_id:
            impression = await repository.session.get(
                RecommendationImpression, payload.impression_id
            )
            if impression is None:
                raise ValueError("linked impression does not exist")
            if payload.item_id and payload.item_id != impression.item_id:
                raise ValueError("event item does not match persisted impression")
        if payload.promotion_decision_id:
            decision = await repository.session.get(
                PromotionDecision, payload.promotion_decision_id
            )
            if decision is None:
                raise ValueError("linked promotion decision does not exist")
    except ValueError as error:
        rejection = EventIngestionRejection(
            rejection_id=_identifier("event-rejection", [payload.event_id, str(error)]),
            event_id=payload.event_id,
            reason=str(error),
            source_values=payload.model_dump(mode="json"),
        )
        await repository.add_rejection(rejection)
        await repository.commit()
        raise
    event = OnlineEvent(
        event_id=payload.event_id,
        user_id=payload.user_id,
        event_type=payload.event_type,
        event_timestamp=payload.timestamp,
        item_id=payload.item_id,
        session_id=payload.session_id,
        recommendation_request_id=payload.recommendation_request_id,
        impression_id=payload.impression_id,
        promotion_decision_id=payload.promotion_decision_id,
        experiment_id=request.experiment_id if request else payload.experiment_id,
        variant_id=request.variant_id if request else payload.variant_id,
        order_id=payload.order_id,
        revenue=payload.revenue,
        quantity=payload.quantity,
        metadata_json=payload.metadata,
        replay_run_id=replay_run_id,
    )
    await repository.add_event(event)
    attribution = await attribute_event(repository, event)
    await repository.commit()
    record_operation("event_ingestion")
    if attribution:
        record_operation("attribution_creation")
    return event, attribution, False


async def attribute_event(
    repository: ExperimentRepository, event: OnlineEvent
) -> AttributionResult | None:
    if event.event_type not in DEFAULT_ATTRIBUTION_WINDOWS or not event.item_id:
        return None
    existing = await repository.get_attribution(event.event_id, event.event_type)
    if existing:
        return existing
    window = DEFAULT_ATTRIBUTION_WINDOWS[event.event_type]
    impression = await repository.qualifying_impression(
        user_id=event.user_id,
        item_id=event.item_id,
        before=event.event_timestamp,
        after=event.event_timestamp - timedelta(seconds=window),
        session_id=event.session_id,
    )
    if impression is None:
        return None
    decision = await repository.promotion_for_request(impression.recommendation_request_id)
    promotion_decision_id = None
    cost = 0.0
    if decision and decision.offered and decision.decided_at < event.event_timestamp:
        promotion_decision_id = decision.promotion_decision_id
        if event.event_type in {"purchase", "promotion_redemption"}:
            discount = float(
                decision.configuration.get("promotion", {}).get("discount_percentage", 0.10)
            )
            cost = float(event.revenue or 0) * discount
    attribution = AttributionResult(
        attribution_id=_identifier("attribution", [event.event_id, event.event_type]),
        event_id=event.event_id,
        attribution_type=event.event_type,
        user_id=event.user_id,
        item_id=event.item_id,
        recommendation_request_id=impression.recommendation_request_id,
        experiment_id=event.experiment_id,
        variant_id=event.variant_id,
        impression_id=impression.impression_id,
        promotion_decision_id=promotion_decision_id,
        rule="last_qualifying_impression",
        window_seconds=window,
        revenue=float(event.revenue or 0),
        promotion_cost=cost,
        configuration={
            "same_user": True,
            "same_item": True,
            "impression_precedes_outcome": True,
            "causal_attribution": False,
        },
    )
    await repository.add_attribution(attribution)
    return attribution


async def analyze_experiment(
    repository: ExperimentRepository,
    experiment_id_value: str,
    *,
    artifact_root: Path,
    replay: bool = False,
) -> ExperimentAnalysis:
    experiment = await repository.get_experiment(experiment_id_value)
    if experiment is None:
        raise ValueError("experiment not found")
    variants = await repository.variants(experiment_id_value)
    rows = await repository.experiment_analysis_rows(experiment_id_value)
    metrics = user_level_variant_metrics(rows)
    operational = await repository.operational_metrics(experiment_id_value)
    assignment_variant_ids = [str(row["variant_id"]) for row in rows]
    observed = {item.variant_id: assignment_variant_ids.count(item.variant_id) for item in variants}
    allocations = {item.variant_id: item.allocation_basis_points for item in variants}
    srm = sample_ratio_mismatch(observed, allocations)
    control = next(item for item in variants if item.is_control)
    comparisons: dict[str, Any] = {}
    for variant in variants:
        if variant.is_control:
            continue
        control_metric = metrics.get(control.variant_id, {})
        treatment_metric = metrics.get(variant.variant_id, {})
        control_total = int(control_metric.get("assigned_users", 0))
        treatment_total = int(treatment_metric.get("assigned_users", 0))
        if control_total and treatment_total:
            binary = binary_metric_comparison(
                round(control_metric.get(experiment.primary_metric, 0.0) * control_total),
                control_total,
                round(treatment_metric.get(experiment.primary_metric, 0.0) * treatment_total),
                treatment_total,
            )
            comparisons[variant.variant_id] = asdict(binary)
        else:
            comparisons[variant.variant_id] = {"status": "insufficient_data"}
    aggregate_guardrails = {
        name: float(operational[name])
        for name in ("empty_recommendation_rate", "fallback_rate", "api_error_rate")
    }
    latency = operational["latency_ms"]
    if isinstance(latency, dict) and latency.get("p95") is not None:
        aggregate_guardrails["p95_latency_ms"] = float(latency["p95"])
    guardrail_results = evaluate_guardrails(aggregate_guardrails, experiment.guardrails)
    first_comparison = next(
        (value for value in comparisons.values() if "absolute_difference" in value), None
    )
    conclusion = conclusion_state(
        sample_size=len(rows),
        primary_difference=(first_comparison or {}).get("absolute_difference"),
        primary_p_value=(first_comparison or {}).get("p_value"),
        srm_status=srm["status"],
        guardrails=guardrail_results,
        replay=replay,
    )
    summary = {
        "experiment_id": experiment_id_value,
        "analysis_unit": "assigned_user",
        "assignment_counts": observed,
        "variant_metrics": metrics,
        "operational_metrics": operational,
        "comparisons_to_control": comparisons,
        "sample_ratio_mismatch": srm,
        "guardrails": guardrail_results,
        "conclusion": conclusion,
        "primary_metric": experiment.primary_metric,
        "secondary_metrics": experiment.secondary_metrics,
        "attribution_configuration": experiment.attribution_configuration,
        "replay_only": replay,
        "limitations": [
            "event attribution is not causal attribution",
            "multiple secondary metrics are not multiplicity-corrected",
            "replay outcomes were not caused by NudgeIQ recommendations",
        ],
    }
    analysis_id = _identifier("experiment-analysis", summary)
    existing = next(
        (
            item
            for item in await repository.analyses(experiment_id_value)
            if item.analysis_id == analysis_id
        ),
        None,
    )
    if existing:
        return existing
    destination = artifact_root / analysis_id
    destination.mkdir(parents=True, exist_ok=False)
    result_path = destination / "results.json"
    result_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    manifest = {
        "artifact_schema_version": "experiment-analysis-v1",
        "experiment_id": experiment_id_value,
        "files": {"results.json": sha256_file(result_path)},
        "replay_only": replay,
    }
    manifest_path = destination / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    record = ExperimentAnalysis(
        analysis_id=analysis_id,
        experiment_id=experiment_id_value,
        analysis_type="replay" if replay else "online",
        status=conclusion,
        summary=summary,
        artifact_path=str(destination),
        artifact_checksum=sha256_file(manifest_path),
    )
    await repository.add_analysis(record)
    await repository.commit()
    return record

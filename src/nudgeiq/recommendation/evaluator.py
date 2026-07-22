"""Offline evaluation using future outcomes and no future training data."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Protocol

from nudgeiq.models.data import EventType, SplitName
from nudgeiq.recommendation.eligibility import eligible_items
from nudgeiq.recommendation.metrics import (
    average_recommendation_popularity,
    catalog_coverage,
    category_diversity,
    hit_rate_at_k,
    ndcg_at_k,
    novelty,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    user_coverage,
)
from nudgeiq.recommendation.schemas import EligibilityPolicy, Recommendation, TrainingEvent


class EvaluableRecommender(Protocol):
    catalog: set[str]
    active_items: set[str]

    def recommend(
        self, user_id: str, k: int, policy: EligibilityPolicy | None = None
    ) -> list[Recommendation]: ...


@dataclass(frozen=True)
class EvaluationSummary:
    metrics: dict[str, float]
    sample_size: int
    exclusions: dict[str, int]
    unavailable_metrics: dict[str, str] | None = None


def relevant_event_types(mode: str) -> set[EventType]:
    if mode == "purchase":
        return {EventType.PURCHASE}
    if mode == "engagement":
        return {EventType.PURCHASE, EventType.ADD_TO_CART, EventType.CLICK}
    raise ValueError("relevance mode must be purchase or engagement")


def evaluate_at_k(
    model: EvaluableRecommender,
    train: list[TrainingEvent],
    future: list[TrainingEvent],
    k: int,
    mode: str,
    policy: EligibilityPolicy,
) -> EvaluationSummary:
    """Evaluate a fitted recommender against a temporally later split."""
    if not train or not future:
        raise ValueError("training and future evaluation events must not be empty")
    if any(event.split_name is not SplitName.TRAIN for event in train):
        raise ValueError("evaluation training input contains a non-training split")
    future_splits = {event.split_name for event in future}
    if len(future_splits) != 1 or not future_splits <= {SplitName.VALIDATION, SplitName.TEST}:
        raise ValueError("future input must contain exactly one validation or test split")
    train_ids = {event.event_id for event in train}
    future_ids = {event.event_id for event in future}
    if train_ids & future_ids:
        raise ValueError("training and future event IDs overlap")
    if max(event.timestamp for event in train) >= min(event.timestamp for event in future):
        raise ValueError("future evaluation events do not occur strictly after training")
    future_users = {event.user_id for event in future}
    positives: dict[str, set[str]] = defaultdict(set)
    for event in future:
        if event.event_type in relevant_event_types(mode):
            positives[event.user_id].add(event.item_id)
    rows: list[tuple[list[str], set[str]]] = []
    exclusion_names = (
        "no_training_history",
        "no_future_positive",
        "unknown_future_item",
        "inactive_future_item",
        "prior_purchase_exclusion",
        "prior_interaction_exclusion",
        "explicit_exclusion_list",
        "insufficient_catalog_candidates",
        "other_eligibility_reason",
    )
    exclusions: dict[str, int] = defaultdict(int, {name: 0 for name in exclusion_names})
    for user_id in future_users:
        relevant = positives.get(user_id, set())
        if not relevant:
            exclusions["no_future_positive"] += 1
            continue
        history = [event for event in train if event.user_id == user_id]
        allowed = eligible_items(model.catalog, model.active_items, history, policy)
        eligible_relevant = relevant & allowed
        if not eligible_relevant:
            history_items = {event.item_id for event in history}
            purchased = {
                event.item_id for event in history if event.event_type is EventType.PURCHASE
            }
            reasons_found = False
            if any(item not in model.catalog for item in relevant):
                exclusions["unknown_future_item"] += 1
                reasons_found = True
            if policy.exclude_inactive and any(
                item in model.catalog and item not in model.active_items for item in relevant
            ):
                exclusions["inactive_future_item"] += 1
                reasons_found = True
            if policy.exclusions & relevant:
                exclusions["explicit_exclusion_list"] += 1
                reasons_found = True
            if policy.exclude_purchased and purchased & relevant:
                exclusions["prior_purchase_exclusion"] += 1
                reasons_found = True
            if policy.exclude_all_interacted and history_items & relevant:
                exclusions["prior_interaction_exclusion"] += 1
                reasons_found = True
            if not reasons_found:
                exclusions["other_eligibility_reason"] += 1
            continue
        recommendations = model.recommend(user_id, k, policy)
        items = [recommendation.item_id for recommendation in recommendations]
        if len(set(items)) < k:
            exclusions["insufficient_catalog_candidates"] += 1
        if not items:
            continue
        rows.append((items, eligible_relevant))
    if not rows:
        return EvaluationSummary(
            metrics={}, sample_size=0, exclusions=dict(exclusions), unavailable_metrics={}
        )
    recommendation_lists = [items for items, _ in rows]
    popularity: dict[str, float] = {event.item_id: 0.0 for event in train}
    for event in train:
        popularity[event.item_id] += 1
    categories: dict[str, str | None] = {
        event.item_id: event.category_id for event in train if event.category_id is not None
    }
    diversity_values = [category_diversity(items, categories) for items in recommendation_lists]
    unavailable: dict[str, str] = {}
    if not any(value is not None for value in diversity_values):
        unavailable["diversity"] = "item category metadata is unavailable for recommended items"
    metrics = {
        "precision": sum(precision_at_k(items, relevant, k) for items, relevant in rows)
        / len(rows),
        "recall": sum(recall_at_k(items, relevant, k) for items, relevant in rows) / len(rows),
        "ndcg": sum(ndcg_at_k(items, relevant, k) for items, relevant in rows) / len(rows),
        "hit_rate": sum(hit_rate_at_k(items, relevant, k) for items, relevant in rows) / len(rows),
        "mrr": sum(reciprocal_rank(items, relevant) for items, relevant in rows) / len(rows),
        "catalog_coverage": catalog_coverage(recommendation_lists, model.catalog),
        "user_coverage": user_coverage(recommendation_lists, k),
        "average_recommendation_popularity": average_recommendation_popularity(
            recommendation_lists, popularity
        ),
        "novelty": novelty(recommendation_lists, popularity, len(train)),
    }
    valid_diversity = [value for value in diversity_values if value is not None]
    if valid_diversity:
        metrics["diversity"] = sum(valid_diversity) / len(valid_diversity)
    return EvaluationSummary(
        metrics=metrics,
        sample_size=len(rows),
        exclusions=dict(exclusions),
        unavailable_metrics=unavailable,
    )


def user_segments(
    train: list[TrainingEvent], future: list[TrainingEvent], low_history_threshold: int
) -> dict[str, list[TrainingEvent]]:
    """Return future events partitioned by training-history length."""
    if low_history_threshold <= 0:
        raise ValueError("low_history_threshold must be positive")
    history_counts: dict[str, int] = defaultdict(int)
    for event in train:
        history_counts[event.user_id] += 1
    segments: dict[str, list[TrainingEvent]] = {
        "warm": [],
        "low_history": [],
        "cold": [],
    }
    for event in future:
        count = history_counts.get(event.user_id, 0)
        if count == 0:
            segments["cold"].append(event)
        elif count < low_history_threshold:
            segments["low_history"].append(event)
        else:
            segments["warm"].append(event)
    return segments

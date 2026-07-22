"""Point-in-time numeric feature aggregation."""

from collections import Counter
from datetime import datetime

from nudgeiq.models.data import EventType
from nudgeiq.ranking.registry import FEATURE_ORDER, SOURCE_NAMES
from nudgeiq.recommendation.schemas import TrainingEvent
from nudgeiq.retrieval.analysis import popularity_bands
from nudgeiq.retrieval.schemas import Candidate


def _days(cutoff: datetime, timestamp: datetime | None) -> float:
    return max(0.0, (cutoff - timestamp).total_seconds() / 86400.0) if timestamp else 0.0


def ranking_features(
    history: list[TrainingEvent], candidate: Candidate, cutoff: datetime
) -> dict[str, float]:
    """Compute features after rejecting any event later than the prediction cutoff."""
    if any(event.timestamp > cutoff for event in history):
        raise ValueError("point-in-time feature history contains a future event")
    user_events = [event for event in history if event.user_id == candidate.user_id]
    item_events = [event for event in history if event.item_id == candidate.item_id]
    pair_events = [event for event in user_events if event.item_id == candidate.item_id]
    item_category = next(
        (event.category_id for event in reversed(history) if event.item_id == candidate.item_id),
        None,
    )
    category_counts = Counter(event.category_id for event in user_events if event.category_id)
    total = max(1, len(history))
    band = popularity_bands(dict(Counter(event.item_id for event in history))).get(
        candidate.item_id, "long_tail"
    )
    values = {
        "user_interaction_count": float(len(user_events)),
        "user_purchase_count": float(
            sum(event.event_type is EventType.PURCHASE for event in user_events)
        ),
        "user_cart_count": float(
            sum(event.event_type is EventType.ADD_TO_CART for event in user_events)
        ),
        "user_click_count": float(
            sum(event.event_type is EventType.CLICK for event in user_events)
        ),
        "user_category_breadth": float(len(category_counts)),
        "days_since_user_event": _days(
            cutoff, max((event.timestamp for event in user_events), default=None)
        ),
        "cold_user": float(not user_events),
        "item_interaction_count": float(len(item_events)),
        "item_purchase_count": float(
            sum(event.event_type is EventType.PURCHASE for event in item_events)
        ),
        "item_cart_count": float(
            sum(event.event_type is EventType.ADD_TO_CART for event in item_events)
        ),
        "item_click_count": float(
            sum(event.event_type is EventType.CLICK for event in item_events)
        ),
        "item_popularity_share": len(item_events) / total,
        "item_popularity_band": {"long_tail": 0.0, "mid_tail": 1.0, "head": 2.0}[band],
        "prior_user_item_count": float(len(pair_events)),
        "prior_purchase": float(
            any(event.event_type is EventType.PURCHASE for event in pair_events)
        ),
        "user_category_affinity": (
            category_counts.get(item_category, 0) / max(1, len(user_events))
            if item_category
            else 0.0
        ),
        "days_since_user_item_event": _days(
            cutoff, max((event.timestamp for event in pair_events), default=None)
        ),
        "number_of_sources": float(candidate.number_of_sources),
        "best_source_rank": float(candidate.minimum_source_rank),
        "reciprocal_rank_aggregate": sum(candidate.normalized_source_scores.values()),
        "fallback_indicator": float(
            any(
                value == "global_popularity_fallback"
                for value in candidate.source_retrieval_types.values()
            )
        ),
        "source_agreement": float(candidate.number_of_sources > 1),
        "prediction_hour": float(cutoff.hour),
        "prediction_weekday": float(cutoff.weekday()),
    }
    for source in SOURCE_NAMES:
        values[f"retrieved_by_{source}"] = float(source in candidate.retrieval_sources)
        values[f"{source}_rank"] = float(candidate.source_ranks.get(source, 0))
        values[f"{source}_raw_score"] = float(candidate.source_scores.get(source, 0.0))
        values[f"{source}_normalized_score"] = float(
            candidate.normalized_source_scores.get(source, 0.0)
        )
    if tuple(values) != FEATURE_ORDER:
        raise AssertionError("feature computation order diverged from registry")
    return values

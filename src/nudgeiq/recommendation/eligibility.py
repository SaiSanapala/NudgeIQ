"""Reusable item eligibility rules for models and evaluation."""

from collections.abc import Iterable

from nudgeiq.models.data import EventType
from nudgeiq.recommendation.schemas import EligibilityPolicy, TrainingEvent


def eligible_items(
    catalog: Iterable[str],
    active_items: set[str],
    user_events: Iterable[TrainingEvent],
    policy: EligibilityPolicy,
) -> set[str]:
    """Return eligible items, excluding purchases or all history as configured."""
    candidates = set(catalog) - policy.exclusions
    if policy.exclude_inactive:
        candidates &= active_items
    history = list(user_events)
    if policy.exclude_all_interacted:
        candidates -= {event.item_id for event in history}
    elif policy.exclude_purchased:
        candidates -= {event.item_id for event in history if event.event_type is EventType.PURCHASE}
    return candidates

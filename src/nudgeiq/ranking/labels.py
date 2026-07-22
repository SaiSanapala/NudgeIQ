"""Future-only graded relevance construction."""

from datetime import datetime, timedelta

from nudgeiq.models.data import EventType
from nudgeiq.ranking.schemas import RelevanceMode
from nudgeiq.recommendation.schemas import TrainingEvent


def relevance_grade(event_type: EventType, mode: RelevanceMode) -> int:
    if mode == "purchase":
        return 4 if event_type is EventType.PURCHASE else 0
    return {
        EventType.PURCHASE: 4,
        EventType.ADD_TO_CART: 3,
        EventType.CLICK: 1,
        EventType.RATING: 1,
    }.get(event_type, 0)


def future_labels(
    events: list[TrainingEvent],
    cutoff: datetime,
    window_end: datetime,
    mode: RelevanceMode,
) -> dict[tuple[str, str], int]:
    """Maximum grade strictly after cutoff and no later than the label-window end."""
    if window_end <= cutoff:
        raise ValueError("label window must end after the feature cutoff")
    labels: dict[tuple[str, str], int] = {}
    for event in events:
        if cutoff < event.timestamp <= window_end:
            key = (event.user_id, event.item_id)
            labels[key] = max(labels.get(key, 0), relevance_grade(event.event_type, mode))
    return labels


def label_window_end(cutoff: datetime, split_end: datetime, horizon_hours: int | None) -> datetime:
    return min(split_end, cutoff + timedelta(hours=horizon_hours)) if horizon_hours else split_end

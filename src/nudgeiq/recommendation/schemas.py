"""Shared training and recommendation records."""

from dataclasses import dataclass, field
from datetime import datetime

from nudgeiq.models.data import EventType, SplitName


@dataclass(frozen=True)
class TrainingEvent:
    event_id: str
    user_id: str
    item_id: str
    event_type: EventType
    timestamp: datetime
    split_name: SplitName
    category_id: str | None = None


@dataclass(frozen=True)
class Recommendation:
    user_id: str
    item_id: str
    rank: int
    score: float
    model_name: str
    model_version: str
    retrieval_source: str
    generated_at: datetime
    raw_score: float | None = None
    normalized_score: float | None = None


@dataclass(frozen=True)
class EligibilityPolicy:
    exclude_inactive: bool = True
    exclude_purchased: bool = True
    exclude_all_interacted: bool = False
    exclusions: frozenset[str] = field(default_factory=frozenset)


def validate_training_events(events: list[TrainingEvent], cutoff: datetime) -> None:
    """Reject empty, non-training, or post-cutoff input at every fit boundary."""
    if not events:
        raise ValueError("training events must not be empty")
    invalid = {event.split_name for event in events if event.split_name is not SplitName.TRAIN}
    if invalid:
        names = sorted(split.value for split in invalid)
        raise ValueError(f"non-training splits supplied to fit: {names}")
    if any(event.timestamp > cutoff for event in events):
        raise ValueError("training events exceed cutoff")

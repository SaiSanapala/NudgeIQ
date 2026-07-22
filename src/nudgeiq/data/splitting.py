"""Leakage-safe temporal split assignment."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from nudgeiq.data.schemas import CanonicalInteraction
from nudgeiq.models.data import SplitName


@dataclass(frozen=True)
class SplitResult:
    assignments: dict[str, SplitName]
    boundaries: dict[str, datetime]
    counts: dict[str, int]
    configuration: dict[str, object]


def global_temporal_split(events: Iterable[CanonicalInteraction]) -> SplitResult:
    """Assign 70/15/15 global chronological splits without splitting timestamp ties."""
    ordered = sorted(events, key=lambda event: (event.event_timestamp, event.event_id))
    if len(ordered) < 3:
        raise ValueError("at least three events are required for temporal splitting")
    timestamps = [event.event_timestamp for event in ordered]
    train_boundary = timestamps[int(len(ordered) * 0.70)]
    validation_boundary = timestamps[int(len(ordered) * 0.85)]
    if validation_boundary <= train_boundary:
        validation_boundary = next(
            (timestamp for timestamp in timestamps if timestamp > train_boundary), train_boundary
        )
    if train_boundary >= validation_boundary:
        raise ValueError("timestamp ties prevent three non-overlapping temporal splits")
    assignments: dict[str, SplitName] = {}
    for event in ordered:
        if event.event_timestamp < train_boundary:
            assignments[event.event_id] = SplitName.TRAIN
        elif event.event_timestamp < validation_boundary:
            assignments[event.event_id] = SplitName.VALIDATION
        else:
            assignments[event.event_id] = SplitName.TEST
    _assert_leakage_safe(ordered, assignments)
    counts = Counter(assignment.value for assignment in assignments.values())
    return SplitResult(
        assignments=assignments,
        boundaries={"validation_start": train_boundary, "test_start": validation_boundary},
        counts=dict(counts),
        configuration={
            "strategy": "global_temporal",
            "train_fraction": 0.70,
            "validation_fraction": 0.15,
        },
    )


def per_user_leave_last_n_split(
    events: Iterable[CanonicalInteraction], last_n: int = 1
) -> SplitResult:
    """Alternative future split: each user's final N events are test events."""
    if last_n < 1:
        raise ValueError("last_n must be positive")
    grouped: dict[str, list[CanonicalInteraction]] = defaultdict(list)
    for event in events:
        grouped[event.user_id].append(event)
    assignments: dict[str, SplitName] = {}
    for user_events in grouped.values():
        ordered = sorted(user_events, key=lambda event: (event.event_timestamp, event.event_id))
        for index, event in enumerate(ordered):
            assignments[event.event_id] = (
                SplitName.TEST if index >= len(ordered) - last_n else SplitName.TRAIN
            )
    return SplitResult(
        assignments=assignments,
        boundaries={},
        counts=dict(Counter(value.value for value in assignments.values())),
        configuration={"strategy": "per_user_leave_last_n", "last_n": last_n},
    )


def _assert_leakage_safe(
    events: list[CanonicalInteraction], assignments: dict[str, SplitName]
) -> None:
    if len(assignments) != len(events):
        raise ValueError("an event appears in more than one split")
    groups: dict[SplitName, list[datetime]] = defaultdict(list)
    for event in events:
        groups[assignments[event.event_id]].append(event.event_timestamp)
    if not all(groups[name] for name in (SplitName.TRAIN, SplitName.VALIDATION, SplitName.TEST)):
        raise ValueError("temporal split contains an empty partition")
    if not (
        max(groups[SplitName.TRAIN])
        < min(groups[SplitName.VALIDATION])
        < min(groups[SplitName.TEST])
    ):
        raise ValueError("temporal leakage detected")

"""Unit tests for canonical normalization, validation, versioning, and splitting."""

from datetime import UTC, datetime, timedelta

import pytest

from nudgeiq.data.fixtures import synthetic_retailrocket_rows
from nudgeiq.data.normalization import (
    deterministic_event_id,
    normalize_retailrocket_event,
    parse_unix_milliseconds,
)
from nudgeiq.data.pipeline import dataset_version_id, manifest_checksum, process_interaction_rows
from nudgeiq.data.schemas import CanonicalInteraction
from nudgeiq.data.splitting import global_temporal_split, per_user_leave_last_n_split
from nudgeiq.models.data import EventType, SplitName


def test_retailrocket_event_mapping_and_deterministic_ids() -> None:
    row = {
        "timestamp": "1704067200000",
        "visitorid": "42",
        "event": "transaction",
        "itemid": "5",
        "transactionid": "9",
    }
    event = normalize_retailrocket_event(row)

    assert event.event_type is EventType.PURCHASE
    assert event.event_timestamp == datetime(2024, 1, 1, tzinfo=UTC)
    assert event.event_id == deterministic_event_id(
        "retailrocket",
        {
            "visitorid": "42",
            "itemid": "5",
            "event": "transaction",
            "timestamp": "1704067200000",
            "transactionid": "9",
        },
    )


def test_timestamp_and_validation_rejections_are_explicit() -> None:
    assert parse_unix_milliseconds("1704067200000") == datetime(2024, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="invalid_timestamp"):
        parse_unix_milliseconds("not-a-time")

    processed = process_interaction_rows(synthetic_retailrocket_rows())
    reasons = {rejection.reason for rejection in processed.rejections}
    assert {
        "duplicate_event_id",
        "invalid_timestamp",
        "missing_user_id",
        "unknown_event_type",
        "missing_item_id",
    } <= reasons
    assert processed.duplicate_count == 1
    assert processed.rows_read == len(synthetic_retailrocket_rows())
    assert processed.summary["summary_scope"] == "full_dataset"


def test_empty_dataset_fails_clearly() -> None:
    with pytest.raises(ValueError, match="empty_dataset"):
        process_interaction_rows([])


def test_dataset_version_and_manifest_are_deterministic() -> None:
    processed = process_interaction_rows(synthetic_retailrocket_rows())
    config = {"source_format": "retailrocket_events_csv", "synthetic_fixture": True}
    assert dataset_version_id("retailrocket", "source", "checksum", config) == dataset_version_id(
        "retailrocket", "source", "checksum", config
    )
    assert manifest_checksum(processed, config) == manifest_checksum(processed, config)


def test_global_temporal_split_keeps_timestamp_ties_together_and_is_leakage_safe() -> None:
    processed = process_interaction_rows(synthetic_retailrocket_rows())
    split = global_temporal_split(processed.interactions)
    grouped: dict[datetime, set[SplitName]] = {}
    events_by_id = {event.event_id: event for event in processed.interactions}
    for event_id, split_name in split.assignments.items():
        grouped.setdefault(events_by_id[event_id].event_timestamp, set()).add(split_name)

    assert len(split.assignments) == len(processed.interactions)
    assert all(len(names) == 1 for names in grouped.values())
    assert set(split.counts) == {"train", "validation", "test"}
    assert split.boundaries["validation_start"] < split.boundaries["test_start"]


def test_per_user_leave_last_n_split() -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    events = [
        CanonicalInteraction(
            event_id=f"e{index}",
            user_id="user",
            item_id="item",
            event_type=EventType.VIEW,
            event_timestamp=start + timedelta(hours=index),
            source="test",
        )
        for index in range(3)
    ]
    split = per_user_leave_last_n_split(events, last_n=1)
    assert split.assignments["e2"] is SplitName.TEST
    assert split.assignments["e0"] is SplitName.TRAIN

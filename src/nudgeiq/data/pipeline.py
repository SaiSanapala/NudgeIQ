"""Pure normalization, validation, deduplication, versioning, and summaries."""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from nudgeiq.data.normalization import normalize_retailrocket_event
from nudgeiq.data.schemas import CanonicalInteraction, CanonicalItem, CanonicalUser, Rejection

Normalizer = Callable[[dict[str, Any]], CanonicalInteraction]


@dataclass(frozen=True)
class ProcessedDataset:
    users: list[CanonicalUser]
    items: list[CanonicalItem]
    interactions: list[CanonicalInteraction]
    rejections: list[Rejection]
    duplicate_count: int
    rows_read: int
    summary: dict[str, Any]


def process_interaction_rows(
    rows: Iterable[dict[str, Any]], normalizer: Normalizer = normalize_retailrocket_event
) -> ProcessedDataset:
    """Normalize records and retain explicit rejection and duplicate accounting."""
    accepted: list[CanonicalInteraction] = []
    rejections: list[Rejection] = []
    seen_event_ids: set[str] = set()
    duplicate_count = 0
    rows_read = 0
    for row_number, row in enumerate(rows, start=1):
        rows_read += 1
        try:
            event = normalizer(row)
        except (TypeError, ValueError) as exc:
            rejections.append(
                Rejection(source_row_id=str(row_number), reason=str(exc), source_values=dict(row))
            )
            continue
        if event.event_id in seen_event_ids:
            duplicate_count += 1
            rejections.append(
                Rejection(
                    source_row_id=str(row_number),
                    reason="duplicate_event_id",
                    source_values=dict(row),
                )
            )
            continue
        seen_event_ids.add(event.event_id)
        accepted.append(event)
    if not accepted:
        raise ValueError("empty_dataset")
    users = _derive_users(accepted)
    items = [
        CanonicalItem(item_id=item_id)
        for item_id in sorted({event.item_id for event in accepted if event.item_id})
    ]
    return ProcessedDataset(
        users=users,
        items=items,
        interactions=accepted,
        rejections=rejections,
        duplicate_count=duplicate_count,
        rows_read=rows_read,
        summary=dataset_summary(accepted, users, items),
    )


def _derive_users(events: list[CanonicalInteraction]) -> list[CanonicalUser]:
    grouped: dict[str, list[CanonicalInteraction]] = defaultdict(list)
    for event in events:
        grouped[event.user_id].append(event)
    return [
        CanonicalUser(
            user_id=user_id,
            first_seen_at=min(event.event_timestamp for event in user_events),
            last_seen_at=max(event.event_timestamp for event in user_events),
            total_interactions=len(user_events),
        )
        for user_id, user_events in sorted(grouped.items())
    ]


def dataset_summary(
    events: list[CanonicalInteraction], users: list[CanonicalUser], items: list[CanonicalItem]
) -> dict[str, Any]:
    """Return measured, full-dataset-only statistics; no feature aggregates are created."""
    event_counts = Counter(event.event_type.value for event in events)
    return {
        "user_count": len(users),
        "item_count": len(items),
        "interaction_count": len(events),
        "event_type_counts": dict(sorted(event_counts.items())),
        "minimum_event_timestamp": min(event.event_timestamp for event in events).isoformat(),
        "maximum_event_timestamp": max(event.event_timestamp for event in events).isoformat(),
        "summary_scope": "full_dataset",
    }


def dataset_version_id(
    dataset_name: str,
    source: str,
    raw_checksum: str,
    configuration: dict[str, Any],
    schema_version: str = "v1",
) -> str:
    """Return a stable ID from source bytes/configuration, not runtime state."""
    payload = json.dumps(
        {
            "dataset_name": dataset_name,
            "source": source,
            "raw_checksum": raw_checksum,
            "configuration": configuration,
            "schema_version": schema_version,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def manifest_checksum(processed: ProcessedDataset, configuration: dict[str, Any]) -> str:
    """Hash normalized content and configuration deterministically."""
    payload = {
        "events": [
            event.model_dump(mode="json", exclude={"ingested_at"})
            for event in sorted(processed.interactions, key=lambda e: e.event_id)
        ],
        "configuration": configuration,
        "schema_version": "v1",
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def file_checksum(path: str) -> str:
    """Calculate a SHA-256 checksum without loading a full file into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as raw_file:
        while chunk := raw_file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def rejection_jsonl(rejections: Iterable[Rejection], dataset_version: str) -> str:
    """Serialize a privacy-aware local rejection report with source values only."""
    return "\n".join(
        rejection.model_copy(update={"dataset_version_id": dataset_version}).model_dump_json()
        for rejection in rejections
    )

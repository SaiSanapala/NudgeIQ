"""Source-specific conversion to canonical interaction records."""

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from nudgeiq.data.schemas import CanonicalInteraction, CanonicalItem
from nudgeiq.models.data import EventType

RETAILROCKET_EVENT_TYPES: dict[str, EventType] = {
    "view": EventType.VIEW,
    "addtocart": EventType.ADD_TO_CART,
    "transaction": EventType.PURCHASE,
}


def parse_unix_milliseconds(value: object) -> datetime:
    """Parse Retailrocket's epoch-millisecond timestamp as UTC."""
    try:
        timestamp = int(str(value))
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid_timestamp") from exc
    return datetime.fromtimestamp(timestamp / 1000, tz=UTC)


def deterministic_event_id(source: str, values: dict[str, Any]) -> str:
    """Create a stable content-derived event ID for idempotent ingestion."""
    payload = json.dumps(
        {"source": source, **values}, sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def normalize_retailrocket_event(row: dict[str, Any]) -> CanonicalInteraction:
    """Normalize one Retailrocket events.csv row."""
    raw_event = str(row.get("event", "")).strip().lower()
    event_type = RETAILROCKET_EVENT_TYPES.get(raw_event)
    if event_type is None:
        raise ValueError("unknown_event_type")
    user_id = str(row.get("visitorid", "")).strip()
    item_id = str(row.get("itemid", "")).strip()
    if not user_id:
        raise ValueError("missing_user_id")
    if not item_id:
        raise ValueError("missing_item_id")
    event_timestamp = parse_unix_milliseconds(row.get("timestamp"))
    event_id = deterministic_event_id(
        "retailrocket",
        {
            "visitorid": user_id,
            "itemid": item_id,
            "event": raw_event,
            "timestamp": row.get("timestamp"),
            "transactionid": row.get("transactionid"),
        },
    )
    return CanonicalInteraction(
        event_id=event_id,
        user_id=user_id,
        item_id=item_id,
        event_type=event_type,
        event_timestamp=event_timestamp,
        source="retailrocket",
        metadata={"transaction_id": row.get("transactionid")} if row.get("transactionid") else {},
    )


def normalize_retailrocket_item(row: dict[str, Any]) -> CanonicalItem:
    """Normalize an item-property record when it describes category or availability."""
    item_id = str(row.get("itemid", "")).strip()
    if not item_id:
        raise ValueError("missing_item_id")
    property_name = str(row.get("property", ""))
    value = str(row.get("value", ""))
    return CanonicalItem(
        item_id=item_id,
        category_id=value if property_name == "categoryid" else None,
        active=value == "1" if property_name == "available" else True,
        metadata={"property": property_name, "value": value},
    )

"""Deterministic raw source rows used by tests and local pipeline smoke checks."""

from datetime import UTC, datetime, timedelta
from typing import Any


def synthetic_retailrocket_rows() -> list[dict[str, Any]]:
    """Return unordered rows with valid data, duplicates, invalid rows, and timestamp ties."""
    start = datetime(2024, 1, 1, tzinfo=UTC)
    event_types = ["view", "addtocart", "transaction"]
    rows: list[dict[str, Any]] = []
    for user_number in range(1, 11):
        for position in range(user_number % 4 + 3):
            timestamp = start + timedelta(hours=position * 2 + user_number)
            if position in (2, 3):
                timestamp = start + timedelta(days=2)  # deliberate boundary ties
            rows.append(
                {
                    "timestamp": str(int(timestamp.timestamp() * 1000)),
                    "visitorid": str(user_number),
                    "event": event_types[position % len(event_types)],
                    "itemid": str((user_number * 3 + position) % 20 + 1),
                    "transactionid": str(user_number) if position % 3 == 2 else "",
                }
            )
    for position in range(6):
        timestamp = start + timedelta(days=4, hours=position)
        rows.append(
            {
                "timestamp": str(int(timestamp.timestamp() * 1000)),
                "visitorid": str(position + 1),
                "event": "view",
                "itemid": str(position + 15),
                "transactionid": "",
            }
        )
    rows.append(dict(rows[0]))
    rows.extend(
        [
            {
                "timestamp": "bad-time",
                "visitorid": "invalid-time",
                "event": "view",
                "itemid": "1",
                "transactionid": "",
            },
            {
                "timestamp": str(int(start.timestamp() * 1000)),
                "visitorid": "",
                "event": "view",
                "itemid": "1",
                "transactionid": "",
            },
            {
                "timestamp": str(int(start.timestamp() * 1000)),
                "visitorid": "invalid-event",
                "event": "wishlist",
                "itemid": "1",
                "transactionid": "",
            },
            {
                "timestamp": str(int(start.timestamp() * 1000)),
                "visitorid": "missing-item",
                "event": "view",
                "itemid": "",
                "transactionid": "",
            },
        ]
    )
    return list(reversed(rows))

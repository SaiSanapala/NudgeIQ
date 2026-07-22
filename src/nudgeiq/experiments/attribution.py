"""Deterministic last-touch event attribution (not causal attribution)."""

from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass(frozen=True)
class ImpressionTouch:
    impression_id: str
    user_id: str
    item_id: str
    timestamp: datetime
    session_id: str | None = None


def last_qualifying_impression(
    impressions: list[ImpressionTouch],
    *,
    user_id: str,
    item_id: str,
    outcome_timestamp: datetime,
    window_seconds: int,
    session_id: str | None = None,
) -> ImpressionTouch | None:
    minimum = outcome_timestamp - timedelta(seconds=window_seconds)
    eligible = [
        impression
        for impression in impressions
        if impression.user_id == user_id
        and impression.item_id == item_id
        and minimum <= impression.timestamp < outcome_timestamp
        and (session_id is None or impression.session_id in {None, session_id})
    ]
    return max(eligible, key=lambda item: (item.timestamp, item.impression_id), default=None)


DEFAULT_ATTRIBUTION_WINDOWS = {
    "click": 1800,
    "add_to_cart": 86400,
    "purchase": 604800,
    "promotion_redemption": 86400,
}

"""Canonical typed records used before database persistence."""

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from nudgeiq.models.data import EventType


class CanonicalUser(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str = Field(min_length=1)
    created_at: datetime | None = None
    first_seen_at: datetime
    last_seen_at: datetime
    total_interactions: int = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("first_seen_at", "last_seen_at", "created_at")
    @classmethod
    def require_timezone(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("timestamp must be timezone-aware")
        return value


class CanonicalItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    item_id: str = Field(min_length=1)
    name: str | None = None
    category_id: str | None = None
    brand: str | None = None
    price: Decimal | None = Field(default=None, ge=0)
    active: bool = True
    created_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CanonicalInteraction(BaseModel):
    model_config = ConfigDict(frozen=True)

    event_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    item_id: str | None = None
    event_type: EventType
    event_timestamp: datetime
    session_id: str | None = None
    source: str = Field(min_length=1)
    recommendation_request_id: str | None = None
    experiment_id: str | None = None
    variant: str | None = None
    promotion_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("event_timestamp", "ingested_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("timestamp must be timezone-aware")
        return value


class Rejection(BaseModel):
    """A rejected source row, kept as a local JSONL artifact by default."""

    dataset_version_id: str | None = None
    source_row_id: str
    reason: str
    source_values: dict[str, Any]
    rejected_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

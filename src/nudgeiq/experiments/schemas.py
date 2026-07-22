"""Validated Milestone 7 experiment and online-event contracts."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ONLINE_EVENT_TYPES = frozenset(
    {
        "impression",
        "view",
        "click",
        "add_to_cart",
        "remove_from_cart",
        "purchase",
        "promotion_impression",
        "promotion_click",
        "promotion_redemption",
    }
)


class VariantConfiguration(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = ""
    allocation_basis_points: int = Field(ge=0, le=10_000)
    is_control: bool = False
    retrieval_configuration_id: str | None = None
    ranking_model_version_id: str | None = None
    uplift_model_version_id: str | None = None
    targeting_policy_version_id: str | None = None
    promotion_enabled: bool = False
    configuration: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_promotion(self) -> "VariantConfiguration":
        if self.promotion_enabled and (
            not self.uplift_model_version_id or not self.targeting_policy_version_id
        ):
            raise ValueError(
                "promotion variants require uplift model and targeting policy versions"
            )
        return self


class ExperimentConfiguration(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    description: str = ""
    hypothesis: str = ""
    experiment_id: str | None = None
    unit_of_randomization: Literal["user"] = "user"
    assignment_salt: str = Field(min_length=1, max_length=255)
    exclusion_group: str | None = None
    priority: int = 0
    primary_metric: str = "conversion_rate"
    secondary_metrics: list[str] = Field(default_factory=lambda: ["click_through_rate"])
    guardrails: dict[str, dict[str, Any]] = Field(default_factory=dict)
    eligibility_rules: dict[str, Any] = Field(default_factory=dict)
    attribution_configuration: dict[str, Any] = Field(
        default_factory=lambda: {
            "click_seconds": 1800,
            "add_to_cart_seconds": 86400,
            "purchase_seconds": 604800,
            "promotion_seconds": 86400,
            "rule": "last_qualifying_impression",
        }
    )
    variants: list[VariantConfiguration] = Field(min_length=2)
    start_at: datetime | None = None
    end_at: datetime | None = None
    source: str = Field(default="api", min_length=1, max_length=128)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_experiment(self) -> "ExperimentConfiguration":
        if sum(item.allocation_basis_points for item in self.variants) != 10_000:
            raise ValueError("variant allocations must total exactly 10000 basis points")
        if len({item.name for item in self.variants}) != len(self.variants):
            raise ValueError("variant names must be unique")
        if sum(item.is_control for item in self.variants) != 1:
            raise ValueError("exactly one control variant is required")
        if self.start_at and self.end_at and self.end_at <= self.start_at:
            raise ValueError("experiment end must be after start")
        return self


class OnlineEventPayload(BaseModel):
    event_id: str = Field(min_length=1, max_length=128)
    user_id: str = Field(min_length=1, max_length=255)
    event_type: str
    timestamp: datetime
    item_id: str | None = None
    session_id: str | None = None
    recommendation_request_id: str | None = None
    impression_id: str | None = None
    promotion_decision_id: str | None = None
    experiment_id: str | None = None
    variant_id: str | None = None
    order_id: str | None = None
    revenue: float | None = Field(default=None, ge=0)
    quantity: int | None = Field(default=None, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("event_type")
    @classmethod
    def supported_event_type(cls, value: str) -> str:
        if value not in ONLINE_EVENT_TYPES:
            raise ValueError(f"unsupported event type: {value}")
        return value

    @field_validator("timestamp")
    @classmethod
    def aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("event timestamp must be timezone-aware")
        return value


class ReplayConfiguration(BaseModel):
    trigger_event_types: tuple[str, ...] = ("view",)
    minimum_request_interval_seconds: int = Field(default=1800, ge=0)
    maximum_speed: bool = True
    acceleration_factor: float = Field(default=1.0, gt=0)
    seed: int = 20260722
    batch_size: int = Field(default=500, ge=1, le=10_000)

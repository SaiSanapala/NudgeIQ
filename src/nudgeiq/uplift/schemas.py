"""Typed records and configurations for synthetic promotion decisions."""

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class PromotionConfiguration:
    promotion_id: str = "discount-10pct-v1"
    promotion_type: str = "percentage_discount"
    discount_percentage: float = 0.10
    minimum_order_value: float = 0.0
    attribution_window_hours: int = 24
    gross_margin_rate: float = 0.35
    assignment_probability: float = 0.5
    random_seed: int = 20260722

    def validate(self) -> None:
        if not 0 < self.assignment_probability < 1:
            raise ValueError("assignment probability must be strictly between zero and one")
        if not 0 <= self.discount_percentage < 1:
            raise ValueError("discount percentage must be in [0, 1)")
        if not 0 < self.gross_margin_rate <= 1:
            raise ValueError("gross margin rate must be in (0, 1]")
        if self.attribution_window_hours <= 0:
            raise ValueError("attribution window must be positive")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


FEATURE_ORDER = (
    "user_interaction_count",
    "user_purchase_count",
    "user_cart_count",
    "user_view_count",
    "item_interaction_count",
    "user_item_view_count",
    "user_item_cart_count",
    "user_item_purchase_count",
    "hours_since_last_interaction",
    "price_sensitivity",
    "cart_abandonment",
    "moderate_intent",
    "recommendation_rank",
    "ranking_score",
    "source_agreement",
    "item_price",
    "expected_order_value",
    "hour_of_day",
    "day_of_week",
)

HIDDEN_COLUMNS = frozenset(
    {
        "p_control_true",
        "p_treated_true",
        "tau_true",
        "outcome_control_true",
        "outcome_treated_true",
    }
)
POST_TREATMENT_COLUMNS = frozenset(
    {
        "treatment",
        "observed_outcome",
        "treatment_cost",
        "realized_revenue",
        "realized_profit",
    }
)


@dataclass(frozen=True)
class UpliftRow:
    context_id: str
    user_id: str
    item_id: str
    decision_timestamp: datetime
    split_name: str
    treatment: int
    observed_outcome: int
    expected_order_value: float
    treatment_cost: float
    realized_revenue: float
    realized_profit: float
    assignment_probability: float
    features: dict[str, float]

    def model_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "context_id": self.context_id,
            "user_id": self.user_id,
            "item_id": self.item_id,
            "decision_timestamp": self.decision_timestamp,
            "split_name": self.split_name,
            "treatment": self.treatment,
            "observed_outcome": self.observed_outcome,
            "expected_order_value": self.expected_order_value,
            "treatment_cost": self.treatment_cost,
            "realized_revenue": self.realized_revenue,
            "realized_profit": self.realized_profit,
            "assignment_probability": self.assignment_probability,
        }
        record.update(self.features)
        return record


@dataclass(frozen=True)
class HiddenTruth:
    context_id: str
    p_control_true: float
    p_treated_true: float
    tau_true: float
    outcome_control_true: int
    outcome_treated_true: int


@dataclass(frozen=True)
class UpliftDataset:
    uplift_dataset_version_id: str
    source_dataset_version_id: str
    simulation_version: str
    feature_set_version: str
    feature_order: tuple[str, ...]
    rows: tuple[UpliftRow, ...]
    hidden_truth: tuple[HiddenTruth, ...]
    promotion: PromotionConfiguration

    def rows_for(self, split_name: str) -> tuple[UpliftRow, ...]:
        if split_name not in {"train", "validation"}:
            raise ValueError(
                "Milestone 6 permits TRAIN or validation contexts only; TEST is locked"
            )
        return tuple(row for row in self.rows if row.split_name == split_name)


def validate_feature_order(feature_order: tuple[str, ...]) -> None:
    prohibited = (HIDDEN_COLUMNS | POST_TREATMENT_COLUMNS).intersection(feature_order)
    if prohibited:
        raise ValueError(f"prohibited causal columns in model features: {sorted(prohibited)}")
    if feature_order != FEATURE_ORDER:
        raise ValueError("uplift feature ordering is incompatible")

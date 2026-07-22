"""Deterministic, transparent randomized promotion simulation."""

import json
import math
from collections import Counter
from hashlib import sha256
from typing import Any

import numpy as np

from nudgeiq.models.data import EventType
from nudgeiq.recommendation.schemas import TrainingEvent
from nudgeiq.uplift.schemas import (
    FEATURE_ORDER,
    HiddenTruth,
    PromotionConfiguration,
    UpliftDataset,
    UpliftRow,
    validate_feature_order,
)


def stable_sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-min(value, 40.0)))
    exp_value = math.exp(max(value, -40.0))
    return exp_value / (1.0 + exp_value)


def uplift_dataset_version_id(dataset_version_id: str, config: PromotionConfiguration) -> str:
    payload = json.dumps(
        {
            "source_dataset": dataset_version_id,
            "simulation_schema": "promotion-simulation-v1",
            "feature_set": "uplift-features-v1",
            "promotion": config.as_dict(),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return "uplift-dataset-" + sha256(payload.encode()).hexdigest()[:20]


def _unit_hash(value: str) -> float:
    return int(sha256(value.encode()).hexdigest()[:12], 16) / float(16**12 - 1)


def _features(event: TrainingEvent, history: list[TrainingEvent]) -> dict[str, float]:
    prior = [item for item in history if item.timestamp < event.timestamp]
    user = [item for item in prior if item.user_id == event.user_id]
    item_history = [item for item in prior if item.item_id == event.item_id]
    pair = [item for item in user if item.item_id == event.item_id]
    counts = Counter(item.event_type for item in user)
    pair_counts = Counter(item.event_type for item in pair)
    last = max((item.timestamp for item in user), default=None)
    hours_since = (event.timestamp - last).total_seconds() / 3600 if last else 24 * 30
    price_sensitivity = 0.2 + 0.7 * _unit_hash("price:" + event.user_id)
    price = 10.0 + 190.0 * _unit_hash("item:" + event.item_id)
    cart_abandonment = float(pair_counts[EventType.ADD_TO_CART] > pair_counts[EventType.PURCHASE])
    engagement = pair_counts[EventType.VIEW] + 2 * pair_counts[EventType.CLICK]
    moderate_intent = float(1 <= engagement <= 5 and pair_counts[EventType.PURCHASE] == 0)
    return {
        "user_interaction_count": float(len(user)),
        "user_purchase_count": float(counts[EventType.PURCHASE]),
        "user_cart_count": float(counts[EventType.ADD_TO_CART]),
        "user_view_count": float(counts[EventType.VIEW]),
        "item_interaction_count": float(len(item_history)),
        "user_item_view_count": float(pair_counts[EventType.VIEW]),
        "user_item_cart_count": float(pair_counts[EventType.ADD_TO_CART]),
        "user_item_purchase_count": float(pair_counts[EventType.PURCHASE]),
        "hours_since_last_interaction": float(min(hours_since, 24 * 365)),
        "price_sensitivity": price_sensitivity,
        "cart_abandonment": cart_abandonment,
        "moderate_intent": moderate_intent,
        "recommendation_rank": float(1 + int(_unit_hash("rank:" + event.event_id) * 20)),
        "ranking_score": _unit_hash("score:" + event.user_id + event.item_id),
        "source_agreement": float(1 + int(_unit_hash("source:" + event.item_id) * 4)),
        "item_price": price,
        "expected_order_value": price * (1.0 + 0.25 * _unit_hash(event.user_id)),
        "hour_of_day": float(event.timestamp.hour),
        "day_of_week": float(event.timestamp.weekday()),
    }


def hidden_probabilities(features: dict[str, float]) -> tuple[float, float, float]:
    """Simulation truth: heterogeneous, bounded, and deliberately multi-factor."""
    logit = (
        -3.0
        + 0.20 * math.log1p(features["user_interaction_count"])
        + 0.28 * features["user_cart_count"]
        + 0.10 * features["user_item_view_count"]
        + 0.22 * features["ranking_score"]
        + 0.08 * math.log1p(features["item_interaction_count"])
        - 0.0025 * features["item_price"]
        - 0.0008 * features["hours_since_last_interaction"]
    )
    p_control = float(np.clip(stable_sigmoid(logit), 0.01, 0.95))
    tau = (
        0.055 * features["price_sensitivity"]
        + 0.060 * features["cart_abandonment"]
        + 0.040 * features["moderate_intent"]
        + 0.018 * features["ranking_score"]
        - 0.065 * max(0.0, p_control - 0.65)
        - 0.045 * float(features["user_item_purchase_count"] > 0)
        - 0.020 * float(features["user_interaction_count"] == 0)
        - 0.020
    )
    tau = float(np.clip(tau, -0.08, 0.22))
    p_treated = float(np.clip(p_control + tau, 0.01, 0.99))
    return p_control, p_treated, p_treated - p_control


def treatment_balance(rows: tuple[UpliftRow, ...]) -> dict[str, Any]:
    treated = sum(row.treatment for row in rows)
    control = len(rows) - treated
    means: dict[str, float] = {}
    for feature in FEATURE_ORDER:
        treated_values = [row.features[feature] for row in rows if row.treatment]
        control_values = [row.features[feature] for row in rows if not row.treatment]
        if treated_values and control_values:
            scale = float(np.std([row.features[feature] for row in rows])) or 1.0
            means[feature] = (
                float(np.mean(treated_values)) - float(np.mean(control_values))
            ) / scale
    return {
        "contexts": len(rows),
        "treated": treated,
        "control": control,
        "treatment_rate": treated / len(rows) if rows else 0.0,
        "standardized_mean_differences": means,
        "maximum_absolute_smd": max((abs(value) for value in means.values()), default=0.0),
    }


def simulate_dataset(
    dataset_version_id: str,
    train_events: list[TrainingEvent],
    validation_events: list[TrainingEvent],
    config: PromotionConfiguration,
) -> UpliftDataset:
    config.validate()
    validate_feature_order(FEATURE_ORDER)
    if not train_events or not validation_events:
        raise ValueError("persisted TRAIN and validation assignments are both required")
    if any(event.split_name.value != "train" for event in train_events):
        raise ValueError("non-TRAIN event supplied to promotion fitting contexts")
    if any(event.split_name.value != "validation" for event in validation_events):
        raise ValueError("validation context source contains another split")
    version = uplift_dataset_version_id(dataset_version_id, config)
    rows: list[UpliftRow] = []
    truths: list[HiddenTruth] = []
    historical = sorted(train_events, key=lambda event: (event.timestamp, event.event_id))
    split_events = {"train": historical, "validation": validation_events}
    for split_index, (split_name, events) in enumerate(split_events.items()):
        rng = np.random.default_rng(config.random_seed + split_index)
        ordered = sorted(events, key=lambda event: (event.timestamp, event.event_id))
        assignments = rng.binomial(1, config.assignment_probability, len(ordered))
        outcome_uniforms = rng.random((len(ordered), 2))
        for index, event in enumerate(ordered):
            # Validation features intentionally use frozen TRAIN history only.
            available = historical if split_name == "validation" else ordered[:index]
            features = _features(event, available)
            p0, p1, tau = hidden_probabilities(features)
            y0 = int(outcome_uniforms[index, 0] < p0)
            y1 = int(outcome_uniforms[index, 1] < p1)
            treatment = int(assignments[index])
            outcome = y1 if treatment else y0
            order_value = features["expected_order_value"]
            cost = treatment * outcome * order_value * config.discount_percentage
            revenue = outcome * order_value
            profit = revenue * config.gross_margin_rate - cost
            context_id = (
                "promotion-context-"
                + sha256(f"{version}:{split_name}:{event.event_id}".encode()).hexdigest()[:20]
            )
            rows.append(
                UpliftRow(
                    context_id,
                    event.user_id,
                    event.item_id,
                    event.timestamp,
                    split_name,
                    treatment,
                    outcome,
                    order_value,
                    cost,
                    revenue,
                    profit,
                    config.assignment_probability,
                    features,
                )
            )
            truths.append(HiddenTruth(context_id, p0, p1, tau, y0, y1))
    return UpliftDataset(
        version,
        dataset_version_id,
        "promotion-simulation-v1",
        "uplift-features-v1",
        FEATURE_ORDER,
        tuple(rows),
        tuple(truths),
        config,
    )

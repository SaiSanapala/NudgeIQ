"""Versioned numeric feature registry for the initial LambdaMART ranker."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path


@dataclass(frozen=True)
class FeatureDefinition:
    name: str
    description: str
    entity_level: str
    source: str
    computation: str
    data_type: str = "float64"
    freshness: str = "computed at prediction cutoff"
    null_handling: str = "zero"
    default_value: float = 0.0
    version: str = "v1"
    leakage_risk: str = "aggregates must be restricted to prediction_timestamp"
    online_available: bool = True
    used_by_initial_ranker: bool = True


_BASE = (
    FeatureDefinition(
        "user_interaction_count", "Historical user events", "user", "interactions", "count"
    ),
    FeatureDefinition(
        "user_purchase_count", "Historical purchases", "user", "interactions", "purchase count"
    ),
    FeatureDefinition(
        "user_cart_count", "Historical cart additions", "user", "interactions", "cart count"
    ),
    FeatureDefinition(
        "user_click_count", "Historical clicks", "user", "interactions", "click count"
    ),
    FeatureDefinition(
        "user_category_breadth", "Distinct historical categories", "user", "items", "distinct count"
    ),
    FeatureDefinition(
        "days_since_user_event",
        "Days since latest user event",
        "user",
        "interactions",
        "cutoff minus max timestamp",
    ),
    FeatureDefinition(
        "cold_user", "No historical interaction", "user", "interactions", "zero history indicator"
    ),
    FeatureDefinition(
        "item_interaction_count", "Historical item events", "item", "interactions", "count"
    ),
    FeatureDefinition(
        "item_purchase_count", "Historical item purchases", "item", "interactions", "purchase count"
    ),
    FeatureDefinition(
        "item_cart_count", "Historical item cart additions", "item", "interactions", "cart count"
    ),
    FeatureDefinition(
        "item_click_count", "Historical item clicks", "item", "interactions", "click count"
    ),
    FeatureDefinition(
        "item_popularity_share",
        "Share of historical events",
        "item",
        "interactions",
        "item count / all count",
    ),
    FeatureDefinition(
        "item_popularity_band",
        "TRAIN-only head=2, mid-tail=1, long-tail=0",
        "item",
        "interactions",
        "cumulative interaction-volume band",
    ),
    FeatureDefinition(
        "prior_user_item_count", "Historical user-item events", "user_item", "interactions", "count"
    ),
    FeatureDefinition(
        "prior_purchase", "Historical user-item purchase", "user_item", "interactions", "indicator"
    ),
    FeatureDefinition(
        "user_category_affinity",
        "Share of user events in item category",
        "user_item",
        "interactions+items",
        "category count / user count",
    ),
    FeatureDefinition(
        "days_since_user_item_event",
        "Days since user-item event",
        "user_item",
        "interactions",
        "cutoff minus max timestamp",
    ),
    FeatureDefinition(
        "number_of_sources",
        "Supporting retrieval sources",
        "retrieval",
        "candidate provenance",
        "count",
    ),
    FeatureDefinition(
        "best_source_rank", "Best source rank", "retrieval", "candidate provenance", "minimum rank"
    ),
    FeatureDefinition(
        "reciprocal_rank_aggregate",
        "Sum of source reciprocal ranks",
        "retrieval",
        "candidate provenance",
        "sum",
    ),
    FeatureDefinition(
        "fallback_indicator",
        "Any source used cold fallback",
        "retrieval",
        "candidate provenance",
        "indicator",
    ),
    FeatureDefinition(
        "source_agreement",
        "More than one source retrieved item",
        "retrieval",
        "candidate provenance",
        "indicator",
    ),
    FeatureDefinition(
        "prediction_hour", "UTC hour at context", "context", "prediction timestamp", "hour"
    ),
    FeatureDefinition(
        "prediction_weekday", "UTC weekday at context", "context", "prediction timestamp", "weekday"
    ),
)

SOURCE_NAMES = ("als", "item_cf", "category", "popularity", "time_decay")


def feature_definitions() -> tuple[FeatureDefinition, ...]:
    source_features: list[FeatureDefinition] = []
    for source in SOURCE_NAMES:
        source_features.extend(
            [
                FeatureDefinition(
                    f"retrieved_by_{source}",
                    f"Retrieved by {source}",
                    "retrieval",
                    "candidate provenance",
                    "indicator",
                ),
                FeatureDefinition(
                    f"{source}_rank",
                    f"Rank from {source}",
                    "retrieval",
                    "candidate provenance",
                    "rank; zero when absent",
                ),
                FeatureDefinition(
                    f"{source}_raw_score",
                    f"Raw score from {source}",
                    "retrieval",
                    "candidate provenance",
                    "source score",
                ),
                FeatureDefinition(
                    f"{source}_normalized_score",
                    f"Reciprocal-rank score from {source}",
                    "retrieval",
                    "candidate provenance",
                    "1/(rank+60)",
                ),
            ]
        )
    return _BASE + tuple(source_features)


FEATURE_ORDER = tuple(item.name for item in feature_definitions())
FEATURE_SET_VERSION = (
    "ranking-features-" + sha256("|".join(FEATURE_ORDER).encode()).hexdigest()[:16]
)


def write_feature_registry(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "feature_set_version": FEATURE_SET_VERSION,
                "features": [asdict(item) for item in feature_definitions()],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def validate_feature_registry(feature_order: tuple[str, ...]) -> None:
    if feature_order != FEATURE_ORDER:
        raise ValueError("ranking feature order does not match the registered feature set")

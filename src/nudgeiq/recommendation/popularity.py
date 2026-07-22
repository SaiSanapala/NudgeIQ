"""Global and category-aware weighted popularity baselines."""

from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from math import exp, log

from nudgeiq.recommendation.eligibility import eligible_items
from nudgeiq.recommendation.schemas import (
    EligibilityPolicy,
    Recommendation,
    TrainingEvent,
    validate_training_events,
)

DEFAULT_WEIGHTS = {"view": 1.0, "click": 2.0, "add_to_cart": 4.0, "purchase": 8.0, "rating": 1.0}


def _float_scores() -> defaultdict[str, float]:
    """Pickle-safe nested defaultdict factory for category artifacts."""
    return defaultdict(float)


def event_weight(event: TrainingEvent, weights: dict[str, float]) -> float:
    return weights.get(event.event_type.value, 0.0)


def decay_weight(timestamp: datetime, cutoff: datetime, half_life_days: float | None) -> float:
    if half_life_days is None:
        return 1.0
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    return exp(-log(2) * max(0.0, (cutoff - timestamp).total_seconds() / 86400) / half_life_days)


class PopularityRecommender:
    model_name = "popularity"

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        half_life_days: float | None = None,
        min_interactions: int = 1,
    ) -> None:
        self.weights = weights or DEFAULT_WEIGHTS.copy()
        self.half_life_days = half_life_days
        self.min_interactions = min_interactions
        self.scores: dict[str, float] = {}
        self.user_events: dict[str, list[TrainingEvent]] = defaultdict(list)
        self.catalog: set[str] = set()
        self.active_items: set[str] = set()
        self.model_version = "unfitted"

    def fit(
        self, events: list[TrainingEvent], active_items: set[str], cutoff: datetime
    ) -> "PopularityRecommender":
        validate_training_events(events, cutoff)
        self.user_events = defaultdict(list)
        self.catalog = set()
        self.scores = {}
        counts: Counter[str] = Counter()
        scores: defaultdict[str, float] = defaultdict(float)
        for event in events:
            self.user_events[event.user_id].append(event)
            self.catalog.add(event.item_id)
            counts[event.item_id] += 1
            scores[event.item_id] += event_weight(event, self.weights) * decay_weight(
                event.timestamp, cutoff, self.half_life_days
            )
        self.active_items = active_items
        self.scores = {
            item: score for item, score in scores.items() if counts[item] >= self.min_interactions
        }
        signature = (
            sorted(event.event_id for event in events),
            sorted(self.weights.items()),
            self.half_life_days,
            self.min_interactions,
            cutoff.isoformat(),
            self.model_name,
            sorted(active_items),
        )
        digest = sha256(repr(signature).encode()).hexdigest()[:12]
        self.model_version = f"{self.model_name}-{digest}"
        return self

    def recommend(
        self, user_id: str, k: int, policy: EligibilityPolicy | None = None
    ) -> list[Recommendation]:
        if k <= 0:
            raise ValueError("k must be positive")
        policy = policy or EligibilityPolicy()
        allowed = eligible_items(
            self.catalog, self.active_items, self.user_events.get(user_id, []), policy
        )
        ranked = sorted(
            ((item, score) for item, score in self.scores.items() if item in allowed),
            key=lambda pair: (-pair[1], pair[0]),
        )[:k]
        now = datetime.now(UTC)
        return [
            Recommendation(
                user_id,
                item,
                index,
                score,
                self.model_name,
                self.model_version,
                "global_popularity",
                now,
            )
            for index, (item, score) in enumerate(ranked, start=1)
        ]

    def save(self, path: str, metadata: dict[str, object]) -> dict[str, object]:
        from nudgeiq.recommendation.artifacts import save_model

        return save_model(self, path, metadata)

    @classmethod
    def load(cls, path: str) -> "PopularityRecommender":
        from nudgeiq.recommendation.artifacts import load_model

        model, _ = load_model(path, cls)
        return model


class CategoryPopularityRecommender(PopularityRecommender):
    model_name = "category_popularity"

    def fit(
        self, events: list[TrainingEvent], active_items: set[str], cutoff: datetime
    ) -> "CategoryPopularityRecommender":
        super().fit(events, active_items, cutoff)
        self.item_categories = {
            event.item_id: event.category_id for event in events if event.category_id
        }
        self.category_scores: dict[str, defaultdict[str, float]] = defaultdict(_float_scores)
        self.user_category_scores: dict[str, defaultdict[str, float]] = defaultdict(_float_scores)
        for event in events:
            if event.category_id and event.item_id in self.scores:
                weight = event_weight(event, self.weights) * decay_weight(
                    event.timestamp, cutoff, self.half_life_days
                )
                self.category_scores[event.category_id][event.item_id] += weight
                self.user_category_scores[event.user_id][event.category_id] += weight
        signature = (self.model_version, sorted(self.item_categories.items()))
        digest = sha256(repr(signature).encode()).hexdigest()[:12]
        self.model_version = f"category-popularity-{digest}"
        return self

    def recommend(
        self, user_id: str, k: int, policy: EligibilityPolicy | None = None
    ) -> list[Recommendation]:
        if k <= 0:
            raise ValueError("k must be positive")
        policy = policy or EligibilityPolicy()
        allowed = eligible_items(
            self.catalog, self.active_items, self.user_events.get(user_id, []), policy
        )
        candidates: dict[str, float] = {}
        sources: dict[str, str] = {}
        categories = sorted(
            self.user_category_scores.get(user_id, {}).items(), key=lambda pair: (-pair[1], pair[0])
        )
        for category, affinity in categories:
            for item, score in self.category_scores[category].items():
                if item in allowed:
                    candidates[item] = candidates.get(item, 0.0) + affinity * score
                    sources[item] = "category_popularity"
        for item, score in self.scores.items():
            if item in allowed:
                candidates.setdefault(item, score)
                sources.setdefault(item, "global_popularity_fallback")
        ranked = sorted(candidates.items(), key=lambda pair: (-pair[1], pair[0]))[:k]
        now = datetime.now(UTC)
        return [
            Recommendation(
                user_id,
                item,
                index,
                score,
                self.model_name,
                self.model_version,
                sources[item],
                now,
            )
            for index, (item, score) in enumerate(ranked, start=1)
        ]

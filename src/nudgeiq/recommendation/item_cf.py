"""Sparse item-to-item cosine collaborative filtering baseline."""

from collections import defaultdict
from datetime import UTC, datetime
from hashlib import sha256

import numpy as np
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from nudgeiq.recommendation.eligibility import eligible_items
from nudgeiq.recommendation.popularity import DEFAULT_WEIGHTS, PopularityRecommender, event_weight
from nudgeiq.recommendation.schemas import (
    EligibilityPolicy,
    Recommendation,
    TrainingEvent,
    validate_training_events,
)


class ItemCFRecommender:
    model_name = "item_cf"

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        neighbors: int = 100,
        similarity_block_size: int = 256,
    ) -> None:
        if neighbors <= 0 or similarity_block_size <= 0:
            raise ValueError("neighbors and similarity_block_size must be positive")
        self.weights = weights or DEFAULT_WEIGHTS.copy()
        self.neighbors = neighbors
        self.similarity_block_size = similarity_block_size
        self.user_events: dict[str, list[TrainingEvent]] = defaultdict(list)
        self.catalog: set[str] = set()
        self.active_items: set[str] = set()
        self.neighbor_scores: dict[str, list[tuple[str, float]]] = {}
        self.model_version = "unfitted"

    def fit(
        self, events: list[TrainingEvent], active_items: set[str], cutoff: datetime
    ) -> "ItemCFRecommender":
        validate_training_events(events, cutoff)
        self.user_events = defaultdict(list)
        self.catalog = set()
        self.neighbor_scores = {}
        users = sorted({event.user_id for event in events})
        items = sorted({event.item_id for event in events})
        user_index = {user: index for index, user in enumerate(users)}
        item_index = {item: index for index, item in enumerate(items)}
        strengths: defaultdict[tuple[int, int], float] = defaultdict(float)
        for event in events:
            self.user_events[event.user_id].append(event)
            self.catalog.add(event.item_id)
            strengths[(user_index[event.user_id], item_index[event.item_id])] += event_weight(
                event, self.weights
            )
        matrix = csr_matrix(
            (
                list(strengths.values()),
                ([key[0] for key in strengths], [key[1] for key in strengths]),
            ),
            shape=(len(users), len(items)),
            dtype=float,
        )
        norms = np.sqrt(matrix.multiply(matrix).sum(axis=0)).A1
        self.neighbor_scores = {}
        for start in range(0, len(items), self.similarity_block_size):
            stop = min(start + self.similarity_block_size, len(items))
            block = (matrix.T @ matrix[:, start:stop]).tocsc()
            for local_index, index in enumerate(range(start, stop)):
                column = block.getcol(local_index).tocoo()
                neighbors = []
                for other_index, value in zip(column.row, column.data, strict=True):
                    if other_index != index and norms[index] and norms[other_index]:
                        score = float(value / (norms[index] * norms[other_index]))
                        neighbors.append((items[other_index], score))
                self.neighbor_scores[items[index]] = sorted(
                    neighbors, key=lambda pair: (-pair[1], pair[0])
                )[: self.neighbors]
        self.active_items = active_items
        signature = (
            sorted(event.event_id for event in events),
            sorted(self.weights.items()),
            self.neighbors,
            cutoff.isoformat(),
            sorted(active_items),
        )
        self.model_version = f"item-cf-{sha256(repr(signature).encode()).hexdigest()[:12]}"
        self.fallback = PopularityRecommender(self.weights).fit(events, active_items, cutoff)
        return self

    def recommend(
        self, user_id: str, k: int, policy: EligibilityPolicy | None = None
    ) -> list[Recommendation]:
        if k <= 0:
            raise ValueError("k must be positive")
        policy = policy or EligibilityPolicy()
        history = self.user_events.get(user_id, [])
        allowed = eligible_items(self.catalog, self.active_items, history, policy)
        scores: defaultdict[str, float] = defaultdict(float)
        sources: dict[str, str] = {}
        for event in history:
            for item, similarity in self.neighbor_scores.get(event.item_id, []):
                if item in allowed:
                    scores[item] += event_weight(event, self.weights) * similarity
                    sources[item] = "item_similarity"
        ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:k]
        if len(ranked) < k:
            existing = {item for item, _ in ranked}
            for fallback in self.fallback.recommend(user_id, k, policy):
                if fallback.item_id not in existing:
                    ranked.append((fallback.item_id, fallback.score))
                    existing.add(fallback.item_id)
                    sources[fallback.item_id] = "global_popularity_fallback"
                if len(ranked) == k:
                    break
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

    def save(self, path: str, metadata: dict[str, object]) -> dict[str, object]:
        from nudgeiq.recommendation.artifacts import save_model

        return save_model(self, path, metadata)

    @classmethod
    def load(cls, path: str) -> "ItemCFRecommender":
        from nudgeiq.recommendation.artifacts import load_model

        model, _ = load_model(path, cls)
        return model

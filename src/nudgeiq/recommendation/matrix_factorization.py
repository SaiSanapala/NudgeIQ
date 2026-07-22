"""Sparse implicit ALS recommender.  It only accepts validated TRAIN events."""

import json
from collections import defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from implicit.als import AlternatingLeastSquares  # type: ignore[import-untyped]

from nudgeiq.recommendation.eligibility import eligible_items
from nudgeiq.recommendation.interaction_matrix import build_interaction_matrix
from nudgeiq.recommendation.popularity import DEFAULT_WEIGHTS, PopularityRecommender
from nudgeiq.recommendation.schemas import EligibilityPolicy, Recommendation, TrainingEvent


class MatrixFactorizationRecommender:
    """Implicit ALS with deterministic external-id mappings and popularity cold fallback."""

    model_name = "matrix_factorization"

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        factors: int = 64,
        regularization: float = 0.05,
        iterations: int = 20,
        alpha: float = 20.0,
        random_state: int = 42,
        num_threads: int = 1,
        half_life_days: float | None = None,
        logarithmic: bool = False,
    ) -> None:
        if factors <= 0 or iterations <= 0 or regularization < 0 or alpha < 0 or num_threads <= 0:
            raise ValueError("invalid ALS configuration")
        self.weights = weights or DEFAULT_WEIGHTS.copy()
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.alpha = alpha
        self.random_state = random_state
        self.num_threads = num_threads
        self.half_life_days = half_life_days
        self.logarithmic = logarithmic
        self.user_ids: tuple[str, ...] = ()
        self.item_ids: tuple[str, ...] = ()
        self.user_index: dict[str, int] = {}
        self.item_index: dict[str, int] = {}
        self.matrix: Any = None
        self.model: Any = None
        self.user_events: dict[str, list[TrainingEvent]] = defaultdict(list)
        self.catalog: set[str] = set()
        self.active_items: set[str] = set()
        self.fallback: PopularityRecommender | None = None
        self.model_version = "unfitted"
        self.matrix_stats: dict[str, float | int] = {}

    def fit(
        self, events: list[TrainingEvent], active_items: set[str], cutoff: datetime
    ) -> "MatrixFactorizationRecommender":
        built = build_interaction_matrix(
            events,
            cutoff,
            weights=self.weights,
            alpha=self.alpha,
            half_life_days=self.half_life_days,
            logarithmic=self.logarithmic,
        )
        self.user_ids, self.item_ids = built.user_ids, built.item_ids
        self.user_index = {value: index for index, value in enumerate(self.user_ids)}
        self.item_index = {value: index for index, value in enumerate(self.item_ids)}
        matrix = built.matrix
        self.matrix = matrix
        self.catalog, self.active_items = set(self.item_ids), set(active_items)
        self.user_events = defaultdict(list)
        for event in events:
            self.user_events[event.user_id].append(event)
        # use_gpu remains false: implicit chooses CPU here, and one thread aids repeatability.
        self.model = AlternatingLeastSquares(
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            random_state=self.random_state,
            num_threads=self.num_threads,
            calculate_training_loss=False,
        )
        self.model.fit(matrix, show_progress=False)
        self.fallback = PopularityRecommender(self.weights).fit(events, active_items, cutoff)
        self.matrix_stats = {
            "users": len(self.user_ids),
            "items": len(self.item_ids),
            "nnz": int(matrix.nnz),
            "sparsity": built.sparsity,
            "total_strength": built.total_strength,
            "memory_bytes": int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes),
        }
        signature = json.dumps(
            {
                "events": sorted(event.event_id for event in events),
                "config": self.configuration(),
                "cutoff": cutoff.isoformat(),
            },
            sort_keys=True,
        )
        self.model_version = f"als-{sha256(signature.encode()).hexdigest()[:12]}"
        return self

    def configuration(self) -> dict[str, Any]:
        return {
            "weights": self.weights,
            "factors": self.factors,
            "regularization": self.regularization,
            "iterations": self.iterations,
            "alpha": self.alpha,
            "random_state": self.random_state,
            "num_threads": self.num_threads,
            "half_life_days": self.half_life_days,
            "logarithmic": self.logarithmic,
        }

    def _allowed(self, user_id: str, policy: EligibilityPolicy) -> set[str]:
        return eligible_items(
            self.catalog, self.active_items, self.user_events.get(user_id, []), policy
        )

    def recommend(
        self, user_id: str, k: int, policy: EligibilityPolicy | None = None
    ) -> list[Recommendation]:
        if k <= 0:
            raise ValueError("k must be positive")
        policy = policy or EligibilityPolicy()
        if self.model is None or self.matrix is None:
            raise ValueError("model is not fitted")
        model = self.model
        matrix = self.matrix
        allowed = self._allowed(user_id, policy)
        if user_id not in self.user_index:
            return self._fallback_recommend(user_id, k, policy)
        user = self.user_index[user_id]
        # implicit's filter_items avoids exposing an unbounded dense candidate vector to callers.
        disallowed = np.asarray(
            [index for item, index in self.item_index.items() if item not in allowed],
            dtype=np.int32,
        )
        ids, scores = model.recommend(
            user,
            matrix[user],
            N=min(k, len(allowed)),
            filter_items=disallowed,
            recalculate_user=False,
        )
        now = datetime.now(UTC)
        recommendations = [
            Recommendation(
                user_id,
                self.item_ids[int(item)],
                rank,
                float(score),
                self.model_name,
                self.model_version,
                "matrix_factorization",
                now,
                float(score),
                None,
            )
            for rank, (item, score) in enumerate(zip(ids, scores, strict=True), 1)
            if self.item_ids[int(item)] in allowed and np.isfinite(score) and float(score) > -1e30
        ]
        if len(recommendations) < k:
            existing = {recommendation.item_id for recommendation in recommendations}
            for fallback in self._fallback_recommend(user_id, k, policy):
                if fallback.item_id not in existing:
                    recommendations.append(
                        Recommendation(
                            user_id,
                            fallback.item_id,
                            len(recommendations) + 1,
                            fallback.score,
                            self.model_name,
                            self.model_version,
                            fallback.retrieval_source,
                            fallback.generated_at,
                            fallback.score,
                            None,
                        )
                    )
                    existing.add(fallback.item_id)
                if len(recommendations) == k:
                    break
        return [
            Recommendation(
                recommendation.user_id,
                recommendation.item_id,
                rank,
                recommendation.score,
                recommendation.model_name,
                recommendation.model_version,
                recommendation.retrieval_source,
                recommendation.generated_at,
                recommendation.raw_score,
                recommendation.normalized_score,
            )
            for rank, recommendation in enumerate(recommendations[:k], 1)
        ]

    def _fallback_recommend(
        self, user_id: str, k: int, policy: EligibilityPolicy
    ) -> list[Recommendation]:
        if self.fallback is None:
            return []
        return [
            Recommendation(
                rec.user_id,
                rec.item_id,
                rec.rank,
                rec.score,
                self.model_name,
                self.model_version,
                "global_popularity_fallback",
                rec.generated_at,
                rec.score,
                None,
            )
            for rec in self.fallback.recommend(user_id, k, policy)
        ]

    def recommend_batch(
        self, user_ids: list[str], k: int, policy: EligibilityPolicy | None = None
    ) -> dict[str, list[Recommendation]]:
        return {user_id: self.recommend(user_id, k, policy) for user_id in user_ids}

    def similar_items(self, item_id: str, k: int) -> list[tuple[str, float]]:
        if self.model is None or item_id not in self.item_index:
            raise KeyError(f"unknown item: {item_id}")
        model = self.model
        ids, scores = model.similar_items(self.item_index[item_id], N=k + 1)
        return [
            (self.item_ids[int(index)], float(score))
            for index, score in zip(ids, scores, strict=True)
            if self.item_ids[int(index)] != item_id
        ][:k]

    def write_artifact_files(self, directory: Path) -> list[str]:
        (directory / "user_mapping.json").write_text(json.dumps(self.user_ids) + "\n")
        (directory / "item_mapping.json").write_text(json.dumps(self.item_ids) + "\n")
        (directory / "configuration.json").write_text(
            json.dumps(self.configuration(), sort_keys=True, indent=2) + "\n"
        )
        return ["user_mapping.json", "item_mapping.json", "configuration.json"]

    def save(self, path: str, metadata: dict[str, object]) -> dict[str, object]:
        from nudgeiq.recommendation.artifacts import save_model

        return save_model(self, path, metadata | {"matrix_statistics": self.matrix_stats})

    @classmethod
    def load(cls, path: str) -> "MatrixFactorizationRecommender":
        from nudgeiq.recommendation.artifacts import load_model

        model, _ = load_model(path, cls)
        return model

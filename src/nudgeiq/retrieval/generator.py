"""Deterministic merge of bounded source candidate pools; no learned ranking occurs here."""

from datetime import UTC, datetime
from typing import Any

from nudgeiq.recommendation.schemas import EligibilityPolicy
from nudgeiq.retrieval.normalization import reciprocal_rank
from nudgeiq.retrieval.schemas import Candidate, CandidateSummary


class CandidateGenerator:
    def __init__(
        self,
        sources: dict[str, Any],
        model_versions: dict[str, str],
        dataset_version_id: str,
        budgets: dict[str, int],
    ) -> None:
        if not sources:
            raise ValueError("at least one candidate source is required")
        unknown = set(budgets) - set(sources)
        if unknown or any(value <= 0 for value in budgets.values()):
            raise ValueError("candidate budgets must be positive and reference configured sources")
        self.sources, self.model_versions = sources, model_versions
        self.dataset_version_id, self.budgets = dataset_version_id, budgets

    def generate(
        self, user_id: str, limit: int, policy: EligibilityPolicy, context_id: str | None = None
    ) -> CandidateSummary:
        if limit <= 0:
            raise ValueError("limit must be positive")
        merged: dict[str, dict[str, Any]] = {}
        counts: dict[str, int] = {}
        for source_name, model in self.sources.items():
            budget = self.budgets.get(source_name, 0)
            if not budget:
                continue
            recommendations = model.recommend(user_id, budget, policy)
            counts[source_name] = len(recommendations)
            for recommendation in recommendations:
                entry = merged.setdefault(
                    recommendation.item_id,
                    {"scores": {}, "ranks": {}, "retrieval_types": {}},
                )
                entry["scores"][source_name] = recommendation.score
                entry["ranks"][source_name] = recommendation.rank
                entry["retrieval_types"][source_name] = recommendation.retrieval_source
        generated_at = datetime.now(UTC)
        candidates = []
        for item_id, entry in merged.items():
            ranks: dict[str, int] = entry["ranks"]
            scores: dict[str, float] = entry["scores"]
            normal = {source: reciprocal_rank(rank) for source, rank in ranks.items()}
            candidates.append(
                Candidate(
                    user_id=user_id,
                    item_id=item_id,
                    retrieval_sources=tuple(sorted(scores)),
                    source_scores=dict(sorted(scores.items())),
                    source_ranks=dict(sorted(ranks.items())),
                    normalized_source_scores=dict(sorted(normal.items())),
                    number_of_sources=len(scores),
                    maximum_source_score=max(scores.values()),
                    minimum_source_rank=min(ranks.values()),
                    generated_at=generated_at,
                    model_versions={
                        source: self.model_versions[source] for source in sorted(scores)
                    },
                    dataset_version_id=self.dataset_version_id,
                    source_retrieval_types=dict(sorted(entry["retrieval_types"].items())),
                    request_context_id=context_id,
                )
            )
        # A rank based ordering makes disparate raw score scales irrelevant and ties reproducible.
        candidates.sort(
            key=lambda item: (
                -sum(item.normalized_source_scores.values()),
                item.minimum_source_rank,
                item.item_id,
            )
        )
        return CandidateSummary(candidates=candidates[:limit], source_counts=counts)

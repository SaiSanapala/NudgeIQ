from datetime import UTC, datetime

import pytest

from nudgeiq.models.data import EventType, SplitName
from nudgeiq.recommendation.schemas import EligibilityPolicy, Recommendation, TrainingEvent
from nudgeiq.retrieval.evaluator import evaluate_candidates
from nudgeiq.retrieval.generator import CandidateGenerator
from nudgeiq.retrieval.metrics import candidate_count_summary, candidate_hit_rate, candidate_recall


class _Source:
    def __init__(self, rows: list[tuple[str, float]]) -> None:
        self.rows = rows

    def recommend(self, user_id: str, k: int, policy: EligibilityPolicy) -> list[Recommendation]:
        now = datetime.now(UTC)
        return [
            Recommendation(user_id, item, rank, score, "source", "v", "source", now)
            for rank, (item, score) in enumerate(self.rows[:k], 1)
        ]


def test_candidate_merge_preserves_provenance_and_uses_rank_normalization() -> None:
    generator = CandidateGenerator(
        {"als": _Source([("i2", 10), ("i1", 1)]), "item_cf": _Source([("i1", 99), ("i3", 2)])},
        {"als": "als-v", "item_cf": "cf-v"},
        "dataset",
        {"als": 2, "item_cf": 2},
    )
    summary = generator.generate("u1", 3, EligibilityPolicy())
    first = next(candidate for candidate in summary.candidates if candidate.item_id == "i1")
    assert first.retrieval_sources == ("als", "item_cf")
    assert first.source_ranks == {"als": 2, "item_cf": 1}
    assert first.normalized_source_scores == {"als": 0.5, "item_cf": 1.0}
    assert first.number_of_sources == 2
    assert first.source_retrieval_types == {"als": "source", "item_cf": "source"}
    assert [candidate.item_id for candidate in summary.candidates] == ["i1", "i2", "i3"]


def test_candidate_provenance_exposes_cold_fallback() -> None:
    source = _Source([("i1", 1)])
    source.recommend = lambda user_id, k, policy: [  # type: ignore[method-assign]
        Recommendation(
            user_id,
            "i1",
            1,
            1.0,
            "matrix_factorization",
            "v",
            "global_popularity_fallback",
            datetime.now(UTC),
        )
    ]
    candidate = (
        CandidateGenerator({"als": source}, {"als": "v"}, "d", {"als": 1})
        .generate("cold", 1, EligibilityPolicy())
        .candidates[0]
    )
    assert candidate.source_retrieval_types == {"als": "global_popularity_fallback"}


def test_candidate_metrics_handle_empty_and_relevant_sets() -> None:
    assert candidate_recall({"i1"}, {"i1", "i2"}) == 0.5
    assert candidate_hit_rate({"i1"}, {"i2"}) == 0.0
    assert candidate_count_summary([], 100)["full_budget_rate"] == 0.0
    assert candidate_count_summary([100, 50], 100)["median_candidate_count"] == 75.0


def test_candidate_evaluation_uses_later_events_only() -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    generator = CandidateGenerator(
        {"popularity": _Source([("i2", 1)])}, {"popularity": "v"}, "dataset", {"popularity": 10}
    )
    train = [TrainingEvent("train", "u1", "i1", EventType.VIEW, start, SplitName.TRAIN)]
    future = [
        TrainingEvent(
            "future", "u1", "i2", EventType.PURCHASE, start.replace(day=2), SplitName.VALIDATION
        )
    ]
    report = evaluate_candidates(generator, train, future, EligibilityPolicy(), ks=(50,))
    assert report["metrics"]["candidate_recall@50"] == 1.0
    bad_future = [TrainingEvent("bad", "u1", "i2", EventType.PURCHASE, start, SplitName.TEST)]

    with pytest.raises(ValueError, match="strictly after"):
        evaluate_candidates(generator, train, bad_future, EligibilityPolicy(), ks=(50,))

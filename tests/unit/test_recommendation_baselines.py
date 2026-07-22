"""Deterministic tests for baseline recommenders and ranking metrics."""

from datetime import UTC, datetime, timedelta

import pytest

from nudgeiq.models.data import EventType, SplitName
from nudgeiq.recommendation.eligibility import eligible_items
from nudgeiq.recommendation.evaluator import evaluate_at_k, relevant_event_types, user_segments
from nudgeiq.recommendation.item_cf import ItemCFRecommender
from nudgeiq.recommendation.metrics import (
    average_recommendation_popularity,
    catalog_coverage,
    category_diversity,
    hit_rate_at_k,
    ndcg_at_k,
    novelty,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    user_coverage,
)
from nudgeiq.recommendation.popularity import (
    CategoryPopularityRecommender,
    PopularityRecommender,
    decay_weight,
)
from nudgeiq.recommendation.schemas import EligibilityPolicy, TrainingEvent


def _events() -> list[TrainingEvent]:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    return [
        TrainingEvent("1", "u1", "a", EventType.PURCHASE, start, SplitName.TRAIN, "c1"),
        TrainingEvent(
            "2", "u1", "b", EventType.VIEW, start + timedelta(days=1), SplitName.TRAIN, "c2"
        ),
        TrainingEvent(
            "3", "u2", "b", EventType.PURCHASE, start + timedelta(days=1), SplitName.TRAIN, "c2"
        ),
        TrainingEvent(
            "4", "u2", "c", EventType.ADD_TO_CART, start + timedelta(days=2), SplitName.TRAIN, "c2"
        ),
        TrainingEvent(
            "5", "u3", "a", EventType.VIEW, start + timedelta(days=2), SplitName.TRAIN, "c1"
        ),
    ]


def test_popularity_weights_decay_and_purchase_eligibility() -> None:
    events = _events()
    model = PopularityRecommender().fit(events, {"a", "b", "c"}, events[-1].timestamp)
    recommendations = model.recommend("new", 3)
    assert recommendations[0].item_id == "a"  # deterministic lexical tie break
    assert "a" not in [recommendation.item_id for recommendation in model.recommend("u1", 3)]
    assert decay_weight(events[0].timestamp, events[-1].timestamp, 1) == pytest.approx(0.25)


def test_category_popularity_and_cf_are_deterministic() -> None:
    events = _events()
    cutoff = events[-1].timestamp
    category = CategoryPopularityRecommender().fit(events, {"a", "b", "c"}, cutoff)
    assert category.recommend("u1", 2)[0].item_id in {"b", "c"}
    cf = ItemCFRecommender(neighbors=2).fit(events, {"a", "b", "c"}, cutoff)
    assert [result.item_id for result in cf.recommend("u1", 2)] == [
        result.item_id for result in cf.recommend("u1", 2)
    ]


def test_eligibility_and_metric_examples() -> None:
    events = _events()
    assert eligible_items({"a", "b", "c"}, {"a", "b", "c"}, events[:2], EligibilityPolicy()) == {
        "b",
        "c",
    }
    recommendations = ["x", "a", "a", "b"]
    relevant = {"a", "c"}
    assert precision_at_k(recommendations, relevant, 2) == 0.5
    assert recall_at_k(recommendations, relevant, 3) == 0.5
    assert ndcg_at_k(recommendations, relevant, 3) == pytest.approx(0.3868528)
    assert hit_rate_at_k(recommendations, relevant, 2) == 1.0
    assert reciprocal_rank(recommendations, relevant) == 0.5
    assert catalog_coverage([["a"], ["b", "b"]], {"a", "b", "c"}) == pytest.approx(2 / 3)
    assert user_coverage([["a", "b"], ["a"]], 2) == 0.5


def test_remaining_metrics_and_edge_cases_are_manually_verified() -> None:
    popularity = {"a": 8.0, "b": 2.0}
    assert average_recommendation_popularity([["a", "b"]], popularity) == 5.0
    assert novelty([["a", "b"]], popularity, 10) == pytest.approx(1.3219280949)
    assert category_diversity(["a", "b", "c"], {"a": "x", "b": "x", "c": "y"}) == pytest.approx(
        2 / 3
    )
    assert category_diversity(["a"], {"a": "x"}) is None
    assert precision_at_k([], {"a"}, 5) == 0.0
    assert recall_at_k(["a"], set(), 5) == 0.0
    assert hit_rate_at_k(["unknown"], {"a"}, 1) == 0.0
    with pytest.raises(ValueError, match="k must be positive"):
        precision_at_k(["a"], {"a"}, 0)
    assert relevant_event_types("purchase") == {EventType.PURCHASE}
    assert EventType.CLICK in relevant_event_types("engagement")
    with pytest.raises(ValueError, match="relevance mode"):
        relevant_event_types("unsupported")


def test_non_training_events_are_rejected_and_cold_users_receive_fallback() -> None:
    events = _events()
    cutoff = events[-1].timestamp
    validation_event = TrainingEvent(
        "future", "u1", "c", EventType.PURCHASE, cutoff, SplitName.VALIDATION, "c2"
    )
    for model in (PopularityRecommender(), CategoryPopularityRecommender(), ItemCFRecommender()):
        with pytest.raises(ValueError, match="non-training splits"):
            model.fit([*events, validation_event], {"a", "b", "c"}, cutoff)

    model = ItemCFRecommender(neighbors=2, similarity_block_size=1).fit(
        events, {"a", "b", "c"}, cutoff
    )
    cold_recommendations = model.recommend("cold-user", 2)
    assert cold_recommendations
    assert all(
        recommendation.retrieval_source == "global_popularity_fallback"
        for recommendation in cold_recommendations
    )
    assert all(len(neighbors) <= 2 for neighbors in model.neighbor_scores.values())

    future = [
        TrainingEvent(
            "cold-positive",
            "cold-user",
            "b",
            EventType.PURCHASE,
            cutoff + timedelta(days=1),
            SplitName.VALIDATION,
            "c2",
        )
    ]
    summary = evaluate_at_k(model, events, future, 2, "purchase", EligibilityPolicy())
    assert summary.sample_size == 1
    assert len(user_segments(events, future, 3)["cold"]) == 1

    overlapping = [
        TrainingEvent(
            events[0].event_id,
            "cold-user",
            "b",
            EventType.PURCHASE,
            cutoff + timedelta(days=1),
            SplitName.VALIDATION,
            "c2",
        )
    ]
    with pytest.raises(ValueError, match="event IDs overlap"):
        evaluate_at_k(model, events, overlapping, 2, "purchase", EligibilityPolicy())


def test_refit_does_not_retain_prior_training_state() -> None:
    events = _events()
    cutoff = events[-1].timestamp
    replacement = [
        TrainingEvent(
            "replacement",
            "new-user",
            "new-item",
            EventType.VIEW,
            cutoff,
            SplitName.TRAIN,
            "new-category",
        )
    ]
    for model in (PopularityRecommender(), CategoryPopularityRecommender(), ItemCFRecommender()):
        model.fit(events, {"a", "b", "c"}, cutoff)
        model.fit(replacement, {"new-item"}, cutoff)
        assert model.catalog == {"new-item"}
        assert set(model.user_events) == {"new-user"}


def test_evaluator_reports_required_metrics_segments_and_explicit_policy() -> None:
    events = _events()
    cutoff = events[-1].timestamp
    model = PopularityRecommender().fit(events, {"a", "b", "c"}, cutoff)
    future = [
        TrainingEvent(
            "future-purchase",
            "u3",
            "b",
            EventType.PURCHASE,
            cutoff + timedelta(days=1),
            SplitName.VALIDATION,
            "c2",
        )
    ]
    summary = evaluate_at_k(
        model,
        events,
        future,
        2,
        "purchase",
        EligibilityPolicy(exclude_purchased=False),
    )
    assert {
        "precision",
        "recall",
        "ndcg",
        "hit_rate",
        "mrr",
        "catalog_coverage",
        "user_coverage",
        "average_recommendation_popularity",
        "novelty",
        "diversity",
    } <= summary.metrics.keys()

    segments = user_segments(
        events,
        future
        + [
            TrainingEvent(
                "cold",
                "new-user",
                "b",
                EventType.PURCHASE,
                cutoff + timedelta(days=1),
                SplitName.VALIDATION,
                "c2",
            )
        ],
        2,
    )
    assert {name: len(rows) for name, rows in segments.items()} == {
        "warm": 0,
        "low_history": 1,
        "cold": 1,
    }

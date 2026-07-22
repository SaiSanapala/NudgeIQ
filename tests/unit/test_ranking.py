"""Manually verifiable Milestone 5 ranking primitives."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from nudgeiq.models.data import EventType, SplitName
from nudgeiq.ranking.artifacts import (
    load_ranking_dataset,
    ranking_dataset_version_id,
    save_ranking_dataset,
)
from nudgeiq.ranking.dataset import temporal_training_cutoff
from nudgeiq.ranking.evaluator import evaluate_rankings, graded_ndcg, oracle_upper_bound
from nudgeiq.ranking.features import ranking_features
from nudgeiq.ranking.labels import future_labels, label_window_end, relevance_grade
from nudgeiq.ranking.model import LambdaMARTRanker, RankerConfiguration
from nudgeiq.ranking.registry import (
    FEATURE_ORDER,
    FEATURE_SET_VERSION,
    feature_definitions,
    validate_feature_registry,
)
from nudgeiq.ranking.schemas import RankingDataset, RankingDatasetConfiguration, RankingRow
from nudgeiq.ranking.service import ranker_version_id, select_ranker_trial
from nudgeiq.ranking.validation import ordered_group_sizes, validate_ranking_dataset
from nudgeiq.recommendation.artifacts import ArtifactError, load_model
from nudgeiq.recommendation.schemas import TrainingEvent
from nudgeiq.retrieval.schemas import Candidate

NOW = datetime(2024, 1, 10, tzinfo=UTC)


def event(
    identifier: str,
    user: str,
    item: str,
    kind: EventType,
    hours: int,
    split: SplitName = SplitName.TRAIN,
) -> TrainingEvent:
    return TrainingEvent(identifier, user, item, kind, NOW + timedelta(hours=hours), split, "c1")


def candidate(user: str, item: str, rank: int = 1) -> Candidate:
    return Candidate(
        user,
        item,
        ("als",),
        {"als": 3.5},
        {"als": rank},
        {"als": 1 / (60 + rank)},
        1,
        3.5,
        rank,
        NOW,
        {"als": "als-v1"},
        "dataset-v1",
        {"als": "matrix_factorization"},
    )


def row(query: str, item: str, label: int, score_rank: int, split: str = "train") -> RankingRow:
    features = ranking_features(
        [event("history", query, "old", EventType.VIEW, -1)],
        candidate(query, item, score_rank),
        NOW,
    )
    return RankingRow(
        query,
        query,
        item,
        split,  # type: ignore[arg-type]
        NOW,
        NOW,
        NOW + timedelta(hours=1),
        label,
        features,
        ("als",),
        {"als": "als-v1"},
    )


def dataset(rows: tuple[RankingRow, ...]) -> RankingDataset:
    return RankingDataset(
        "dataset-v1",
        "retrieval-v1",
        FEATURE_SET_VERSION,
        FEATURE_ORDER,
        rows,
        RankingDatasetConfiguration(candidate_limit=10),
    )


def test_temporal_labels_and_tied_cutoff() -> None:
    events = [
        event("a", "u", "i1", EventType.VIEW, 0),
        event("b", "u", "i2", EventType.CLICK, 1),
        event("c", "u", "i2", EventType.ADD_TO_CART, 1),
        event("d", "u", "i2", EventType.PURCHASE, 2),
    ]
    cutoff = temporal_training_cutoff(events, 0.7)
    assert cutoff == NOW + timedelta(hours=1)
    assert all(item.timestamp <= cutoff for item in events[:3])
    labels = future_labels(events, cutoff, NOW + timedelta(hours=2), "engagement")
    assert labels == {("u", "i2"): 4}
    assert relevance_grade(EventType.ADD_TO_CART, "engagement") == 3
    assert relevance_grade(EventType.ADD_TO_CART, "purchase") == 0
    assert label_window_end(NOW, NOW + timedelta(days=2), 24) == NOW + timedelta(days=1)


def test_point_in_time_features_and_provenance() -> None:
    history = [
        event("a", "u", "old", EventType.VIEW, -3),
        event("b", "u", "i", EventType.PURCHASE, -2),
    ]
    values = ranking_features(history, candidate("u", "i"), NOW)
    assert tuple(values) == FEATURE_ORDER
    assert values["user_interaction_count"] == 2
    assert values["prior_purchase"] == 1
    assert values["retrieved_by_als"] == 1
    assert values["als_raw_score"] == 3.5
    assert values["fallback_indicator"] == 0
    with pytest.raises(ValueError, match="future event"):
        ranking_features(
            history + [event("future", "u", "i", EventType.VIEW, 1)], candidate("u", "i"), NOW
        )


def test_feature_registry_and_configuration_validation() -> None:
    definitions = feature_definitions()
    assert len({feature.name for feature in definitions}) == len(definitions)
    assert all(feature.leakage_risk for feature in definitions)
    RankingDatasetConfiguration().validate()
    with pytest.raises(ValueError, match="fraction"):
        RankingDatasetConfiguration(train_history_fraction=1).validate()
    with pytest.raises(ValueError, match="candidate_limit"):
        RankingDatasetConfiguration(candidate_limit=0).validate()
    with pytest.raises(ValueError, match="label_horizon"):
        RankingDatasetConfiguration(label_horizon_hours=0).validate()
    with pytest.raises(ValueError, match="feature order"):
        validate_feature_registry(tuple(reversed(FEATURE_ORDER)))
    with pytest.raises(ValueError, match="label window"):
        future_labels([], NOW, NOW, "engagement")


def test_group_validation_rejects_malformed_data() -> None:
    rows = (row("u1", "i1", 1, 1), row("u1", "i2", 0, 2), row("u2", "i3", 1, 1))
    assert validate_ranking_dataset(dataset(rows)) == {"groups": 2, "rows": 3}
    assert ordered_group_sizes(list(rows)) == [2, 1]
    duplicate = replace(rows[1], item_id="i1")
    with pytest.raises(ValueError, match="duplicate"):
        validate_ranking_dataset(dataset((rows[0], duplicate)))
    noncontiguous = [rows[0], rows[2], rows[1]]
    with pytest.raises(ValueError, match="contiguous"):
        ordered_group_sizes(noncontiguous)
    with pytest.raises(ValueError, match="grades"):
        validate_ranking_dataset(dataset((replace(rows[0], label=5),)))


def test_ranking_dataset_artifact_round_trip_and_corruption(tmp_path: Path) -> None:
    original = dataset((row("u1", "i1", 1, 1), row("u1", "i2", 0, 2)))
    path = tmp_path / "ranking"
    manifest = save_ranking_dataset(original, path, {"groups": 1})
    restored, verified = load_ranking_dataset(path)
    assert restored.rows == original.rows
    assert verified["manifest_checksum"] == manifest["manifest_checksum"]
    assert ranking_dataset_version_id("d", "r", "f", {"a": 1}) == ranking_dataset_version_id(
        "d", "r", "f", {"a": 1}
    )
    (path / "ranking.parquet").write_bytes(b"corrupt")
    with pytest.raises(ArtifactError, match="checksum"):
        load_ranking_dataset(path)
    with pytest.raises(FileExistsError, match="overwrite"):
        save_ranking_dataset(original, path, {"groups": 1})


def test_lambdamart_group_fit_save_load_and_feature_order(tmp_path: Path) -> None:
    rows = [
        row("u1", "i1", 4, 2),
        row("u1", "i2", 0, 1),
        row("u2", "i3", 0, 2),
        row("u2", "i4", 3, 1),
    ]
    config = RankerConfiguration(n_estimators=8, num_leaves=3, min_child_samples=1)
    model = LambdaMARTRanker(config).fit(rows)
    model.model_version = "ranker-v1"
    predictions = model.predict(rows)
    manifest = model.save(str(tmp_path / "model"), {"dataset_version_id": "d"})
    restored, verified = load_model(tmp_path / "model", LambdaMARTRanker)
    assert LambdaMARTRanker.load(str(tmp_path / "model")).model_version == "ranker-v1"
    assert np.array_equal(predictions, restored.predict(rows))
    assert verified["manifest_checksum"] == manifest["manifest_checksum"]
    malformed = replace(rows[0], features=dict(reversed(rows[0].features.items())))
    with pytest.raises(ValueError, match="ordered"):
        model.predict([malformed])
    with pytest.raises(ValueError, match="TRAIN"):
        LambdaMARTRanker(config).fit([replace(rows[0], split_name="validation")])


def test_ranker_configuration_and_unfitted_failures(tmp_path: Path) -> None:
    for configuration in (
        RankerConfiguration(n_estimators=0),
        RankerConfiguration(learning_rate=0),
        RankerConfiguration(num_leaves=1),
        RankerConfiguration(feature_fraction=0),
        RankerConfiguration(reg_alpha=-1),
    ):
        with pytest.raises(ValueError):
            configuration.validate()
    unfitted = LambdaMARTRanker()
    with pytest.raises(ValueError, match="not fitted"):
        unfitted.predict([row("u", "i", 1, 1)])
    with pytest.raises(ValueError, match="not fitted"):
        unfitted.feature_importance()
    with pytest.raises(ValueError, match="not fitted"):
        unfitted.write_artifact_files(tmp_path)


def test_ranking_metrics_and_failure_separation_are_manual() -> None:
    rows = [row("u1", "relevant", 4, 2, "validation"), row("u1", "other", 0, 1, "validation")]
    report = evaluate_rankings(rows, np.asarray([1.0, 0.0]))
    learned = cast(dict[str, dict[str, float]], report["comparisons"])["lambdamart"]
    assert learned["precision@5"] == pytest.approx(0.2)
    assert learned["recall@5"] == 1.0
    assert learned["ndcg@5"] == 1.0
    assert report["groups_without_positive_candidate"] == 0
    long_tail = cast(dict[str, dict[str, float]], report["long_tail"])
    assert all("positive_sample_size" in values for values in long_tail.values())
    assert all("ranking_recall_among_retrieved@20" in values for values in long_tail.values())
    assert report["unavailable_baselines"] == {
        "category_only": "source category is absent from the selected retrieval configuration",
        "item_cf_only": "source item_cf is absent from the selected retrieval configuration",
        "popularity_only": "source popularity is absent from the selected retrieval configuration",
    }
    assert oracle_upper_bound(rows, 1) == 1.0
    assert graded_ndcg(rows, 1) == 1.0
    assert graded_ndcg(list(reversed(rows)), 2) < 1.0
    no_positive = [replace(item, label=0) for item in rows]
    assert (
        evaluate_rankings(no_positive, np.asarray([1.0, 0.0]))["groups_without_positive_candidate"]
        == 1
    )


def test_ranker_version_and_deterministic_tuning_selection() -> None:
    config = RankerConfiguration()
    assert ranker_version_id("rd", "r", "f", config, "code") == ranker_version_id(
        "rd", "r", "f", config, "code"
    )
    trials = [
        {
            "trial_id": "b",
            "status": "completed",
            "configuration": {"num_leaves": 31},
            "metrics": {"ndcg@10": 0.5, "recall@20": 0.6, "mrr@20": 0.4},
        },
        {
            "trial_id": "a",
            "status": "completed",
            "configuration": {"num_leaves": 15},
            "metrics": {"ndcg@10": 0.5, "recall@20": 0.6, "mrr@20": 0.4},
        },
        {
            "trial_id": "failed",
            "status": "failed",
            "configuration": {"num_leaves": 3},
            "metrics": {},
        },
    ]
    assert select_ranker_trial(trials)["trial_id"] == "a"
    with pytest.raises(ValueError, match="no ranker"):
        select_ranker_trial([trials[-1]])

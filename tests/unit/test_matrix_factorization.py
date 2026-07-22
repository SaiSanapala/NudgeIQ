from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from nudgeiq.models.data import EventType, SplitName
from nudgeiq.recommendation.artifacts import ArtifactError, load_model
from nudgeiq.recommendation.interaction_matrix import build_interaction_matrix
from nudgeiq.recommendation.matrix_factorization import MatrixFactorizationRecommender
from nudgeiq.recommendation.schemas import TrainingEvent


def _events() -> list[TrainingEvent]:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    rows = [
        ("u1", "i1", EventType.VIEW),
        ("u1", "i2", EventType.PURCHASE),
        ("u2", "i1", EventType.CLICK),
        ("u2", "i3", EventType.PURCHASE),
        ("u3", "i2", EventType.CLICK),
        ("u3", "i3", EventType.VIEW),
    ]
    return [
        TrainingEvent(
            str(index), user, item, event, start + timedelta(days=index), SplitName.TRAIN, "c"
        )
        for index, (user, item, event) in enumerate(rows)
    ]


def test_sparse_matrix_is_deterministic_and_aggregates_confidence() -> None:
    events = _events() + [_events()[0]]
    matrix = build_interaction_matrix(events, datetime(2024, 1, 8, tzinfo=UTC), alpha=2)
    assert matrix.matrix.shape == (3, 3)
    assert matrix.matrix.nnz == 6
    assert matrix.user_ids == ("u1", "u2", "u3")
    assert matrix.item_ids == ("i1", "i2", "i3")
    assert matrix.matrix.toarray()[0, 0] == 4  # two view strengths, scaled by alpha
    assert 0 < matrix.sparsity < 1


def test_matrix_rejects_future_or_non_train_events() -> None:
    event = _events()[0]
    with pytest.raises(ValueError, match="non-training"):
        build_interaction_matrix(
            [event.__class__(**{**event.__dict__, "split_name": SplitName.TEST})], event.timestamp
        )


def test_als_known_unknown_and_artifact_round_trip(tmp_path: Path) -> None:
    events = _events()
    cutoff = datetime(2024, 1, 8, tzinfo=UTC)
    model = MatrixFactorizationRecommender(factors=2, iterations=2).fit(
        events, {"i1", "i2", "i3"}, cutoff
    )
    known = model.recommend("u1", 3)
    cold = model.recommend("new-user", 2)
    assert all(item.item_id in model.catalog for item in known)
    assert all(item.retrieval_source == "global_popularity_fallback" for item in cold)
    assert model.similar_items("i1", 2)[0][0] != "i1"
    manifest = model.save(
        str(tmp_path / "als"), {"dataset_version_id": "dataset", "split_name": "train"}
    )
    restored, loaded = load_model(tmp_path / "als", MatrixFactorizationRecommender)
    assert loaded["manifest_checksum"] == manifest["manifest_checksum"]
    assert restored.user_ids == model.user_ids
    assert [(row.item_id, row.score) for row in restored.recommend("u1", 3)] == [
        (row.item_id, row.score) for row in known
    ]
    (tmp_path / "als" / "user_mapping.json").write_text("corrupt\n")
    with pytest.raises(ArtifactError, match="checksum"):
        load_model(tmp_path / "als", MatrixFactorizationRecommender)

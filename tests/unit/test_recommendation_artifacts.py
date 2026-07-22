from datetime import UTC, datetime
from pathlib import Path

import pytest

from nudgeiq.models.data import EventType, SplitName
from nudgeiq.recommendation.artifacts import ArtifactError, load_model
from nudgeiq.recommendation.item_cf import ItemCFRecommender
from nudgeiq.recommendation.popularity import CategoryPopularityRecommender, PopularityRecommender
from nudgeiq.recommendation.schemas import TrainingEvent


def _event() -> TrainingEvent:
    return TrainingEvent(
        "e1", "u1", "i1", EventType.PURCHASE, datetime(2024, 1, 1, tzinfo=UTC), SplitName.TRAIN
    )


def test_artifact_round_trip_and_checksum(tmp_path: Path) -> None:
    model = PopularityRecommender().fit([_event()], {"i1", "i2"}, _event().timestamp)
    manifest = model.save(str(tmp_path / "model"), {"dataset_version_id": "dataset"})
    restored, loaded_manifest = load_model(tmp_path / "model", PopularityRecommender)
    cached, _ = load_model(tmp_path / "model", PopularityRecommender)
    assert cached is restored
    assert manifest["files"] == loaded_manifest["files"]
    assert [
        (item.item_id, item.rank, item.score, item.model_version)
        for item in restored.recommend("new", 1)
    ] == [
        (item.item_id, item.rank, item.score, item.model_version)
        for item in model.recommend("new", 1)
    ]


def test_artifact_rejects_overwrite_and_corruption(tmp_path: Path) -> None:
    model = PopularityRecommender().fit([_event()], {"i1"}, _event().timestamp)
    path = tmp_path / "model"
    model.save(str(path), {})
    with pytest.raises(FileExistsError):
        model.save(str(path), {})
    (path / "model.pkl").write_bytes(b"corrupted")
    with pytest.raises(ArtifactError, match="checksum"):
        load_model(path)


def test_artifact_rejects_missing_and_invalid_manifest(tmp_path: Path) -> None:
    with pytest.raises(ArtifactError, match="incomplete"):
        load_model(tmp_path / "missing")
    invalid = tmp_path / "invalid"
    invalid.mkdir()
    (invalid / "model.pkl").write_bytes(b"state")
    (invalid / "manifest.json").write_text("not-json")
    with pytest.raises(ArtifactError, match="manifest is invalid"):
        load_model(invalid)


@pytest.mark.parametrize(
    "model",
    [
        PopularityRecommender(),
        PopularityRecommender(half_life_days=7),
        CategoryPopularityRecommender(),
        ItemCFRecommender(neighbors=2, similarity_block_size=1),
    ],
)
def test_every_baseline_round_trips(tmp_path: Path, model: object) -> None:
    events = [
        _event(),
        TrainingEvent(
            "e2",
            "u2",
            "i2",
            EventType.VIEW,
            datetime(2024, 1, 1, tzinfo=UTC),
            SplitName.TRAIN,
            "category",
        ),
    ]
    fitted = model.fit(events, {"i1", "i2"}, events[-1].timestamp)  # type: ignore[attr-defined]
    path = tmp_path / fitted.model_name
    fitted.save(str(path), {"dataset_version_id": "dataset"})
    restored, _ = load_model(path, type(fitted))
    expected = [(result.item_id, result.score) for result in fitted.recommend("cold", 2)]
    actual = [(result.item_id, result.score) for result in restored.recommend("cold", 2)]
    assert actual == expected

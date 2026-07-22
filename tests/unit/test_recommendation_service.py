from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest

from nudgeiq.models.data import EventType, SplitName
from nudgeiq.models.recommendation import EvaluationResult, ModelVersion, TrainingStatus
from nudgeiq.recommendation.schemas import EligibilityPolicy, TrainingEvent
from nudgeiq.recommendation.service import (
    evaluate_persisted_model,
    model_version_id,
    train_from_persisted_split,
)
from nudgeiq.repositories.recommendation import PersistedSplitData, RecommendationRepository


class FakeRepository:
    def __init__(self) -> None:
        timestamp = datetime(2024, 1, 1, tzinfo=UTC)
        self.training = PersistedSplitData(
            dataset_version_id="dataset",
            split_name=SplitName.TRAIN,
            events=[
                TrainingEvent(
                    "event", "user", "item", EventType.PURCHASE, timestamp, SplitName.TRAIN
                ),
                TrainingEvent(
                    "event-2", "user", "other", EventType.VIEW, timestamp, SplitName.TRAIN
                ),
                TrainingEvent("event-3", "low", "item", EventType.VIEW, timestamp, SplitName.TRAIN),
            ],
            active_items={"item", "other"},
            minimum_timestamp=timestamp,
            maximum_timestamp=timestamp,
            split_configuration={"method": "global_temporal"},
        )
        self.record: ModelVersion | None = None
        self.transitions: list[TrainingStatus] = []
        self.load_calls: list[tuple[str, datetime | None]] = []
        future_timestamp = datetime(2024, 1, 2, tzinfo=UTC)
        self.future = PersistedSplitData(
            dataset_version_id="dataset",
            split_name=SplitName.VALIDATION,
            events=[
                TrainingEvent(
                    "future-warm",
                    "user",
                    "other",
                    EventType.PURCHASE,
                    future_timestamp,
                    SplitName.VALIDATION,
                ),
                TrainingEvent(
                    "future-low",
                    "low",
                    "other",
                    EventType.PURCHASE,
                    future_timestamp,
                    SplitName.VALIDATION,
                ),
                TrainingEvent(
                    "future-cold",
                    "cold",
                    "other",
                    EventType.PURCHASE,
                    future_timestamp,
                    SplitName.VALIDATION,
                ),
            ],
            active_items={"item", "other"},
            minimum_timestamp=future_timestamp,
            maximum_timestamp=future_timestamp,
            split_configuration={"method": "global_temporal"},
        )
        self.evaluations: list[EvaluationResult] = []

    async def load_training_data(
        self, dataset_version_id: str, cutoff: datetime | None = None
    ) -> PersistedSplitData:
        self.load_calls.append((dataset_version_id, cutoff))
        return self.training

    async def get_model(self, model_version: str) -> ModelVersion | None:
        return (
            self.record if self.record and self.record.model_version_id == model_version else None
        )

    async def load_split(
        self, dataset_version_id: str, split_name: SplitName
    ) -> PersistedSplitData:
        assert dataset_version_id == "dataset"
        assert split_name is SplitName.VALIDATION
        return self.future

    async def create_model(self, model: ModelVersion) -> None:
        self.record = model
        self.transitions.append(model.training_status)

    async def mark_model(self, model: ModelVersion, status: TrainingStatus, **values: Any) -> None:
        model.training_status = status
        for key, value in values.items():
            setattr(model, key, value)
        self.transitions.append(status)

    async def commit(self) -> None:
        return None

    async def rollback(self) -> None:
        return None

    async def add_evaluation_results(self, results: list[EvaluationResult]) -> None:
        self.evaluations = results


def test_model_version_is_canonical_and_captures_identity() -> None:
    cutoff = datetime(2024, 1, 1, tzinfo=UTC)
    first = model_version_id(
        "popularity", "dataset", cutoff, {"b": 2, "a": 1}, {"exclude": True}, "git-1"
    )
    reordered = model_version_id(
        "popularity", "dataset", cutoff, {"a": 1, "b": 2}, {"exclude": True}, "git-1"
    )
    changed_code = model_version_id(
        "popularity", "dataset", cutoff, {"a": 1, "b": 2}, {"exclude": True}, "git-2"
    )
    assert first == reordered
    assert changed_code != first


@pytest.mark.asyncio
async def test_training_uses_loader_and_persists_lifecycle(tmp_path: Path) -> None:
    fake = FakeRepository()
    record = await train_from_persisted_split(
        cast(RecommendationRepository, fake),
        kind="popularity",
        dataset_version_id="dataset",
        configuration={},
        artifact_root=tmp_path,
        code_version="git-1",
    )
    assert fake.load_calls == [("dataset", None)]
    assert fake.transitions == [
        TrainingStatus.PENDING,
        TrainingStatus.RUNNING,
        TrainingStatus.COMPLETED,
    ]
    assert record.artifact_checksum


@pytest.mark.asyncio
async def test_artifact_failure_is_persisted_as_failed(tmp_path: Path) -> None:
    fake = FakeRepository()
    destination = (
        tmp_path
        / "popularity"
        / model_version_id(
            "popularity",
            "dataset",
            fake.training.maximum_timestamp,
            {},
            {},
            "git-1",
        )
    )
    destination.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        await train_from_persisted_split(
            cast(RecommendationRepository, fake),
            kind="popularity",
            dataset_version_id="dataset",
            configuration={},
            artifact_root=tmp_path,
            code_version="git-1",
        )
    assert fake.transitions[-1] is TrainingStatus.FAILED


@pytest.mark.asyncio
async def test_evaluation_persists_all_k_values_and_user_segments(tmp_path: Path) -> None:
    fake = FakeRepository()
    record = await train_from_persisted_split(
        cast(RecommendationRepository, fake),
        kind="popularity",
        dataset_version_id="dataset",
        configuration={},
        artifact_root=tmp_path,
        code_version="git-1",
    )
    results = await evaluate_persisted_model(
        cast(RecommendationRepository, fake),
        model_version_id=record.model_version_id,
        evaluated_split=SplitName.VALIDATION,
        policy=EligibilityPolicy(exclude_purchased=False),
        low_history_threshold=2,
    )
    assert results == fake.evaluations
    assert {result.metric_k for result in results if result.metric_k is not None} == {5, 10, 20}
    assert {result.user_segment for result in results} == {
        "all",
        "warm",
        "low_history",
        "cold",
    }
    assert all(result.evaluation_configuration["eligibility"] for result in results)

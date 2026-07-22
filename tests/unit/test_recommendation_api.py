import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import cast

import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

import nudgeiq.api.recommendation_routes as routes
from nudgeiq.models.data import EventType, SplitName
from nudgeiq.models.recommendation import EvaluationResult, ModelVersion, TrainingStatus
from nudgeiq.recommendation.artifacts import sha256_file
from nudgeiq.recommendation.popularity import PopularityRecommender
from nudgeiq.recommendation.schemas import TrainingEvent


class FakeRepository:
    def __init__(self, model: ModelVersion, evaluation: EvaluationResult) -> None:
        self.model = model
        self.evaluation = evaluation

    async def get_model(self, model_version_id: str) -> ModelVersion | None:
        return self.model if model_version_id == self.model.model_version_id else None

    async def list_models(self) -> list[ModelVersion]:
        return [self.model]

    async def list_evaluations(self) -> list[EvaluationResult]:
        return [self.evaluation]


@pytest.mark.asyncio
async def test_model_admin_endpoints_and_corruption_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timestamp = datetime(2024, 1, 1, tzinfo=UTC)
    fitted = PopularityRecommender().fit(
        [TrainingEvent("event", "user", "item", EventType.VIEW, timestamp, SplitName.TRAIN)],
        {"item"},
        timestamp,
    )
    fitted.model_version = "model-version"
    artifact_path = tmp_path / "artifact"
    manifest = fitted.save(str(artifact_path), {"dataset_version_id": "dataset"})
    model = ModelVersion(
        model_version_id="model-version",
        model_name="popularity",
        model_type="baseline",
        algorithm="popularity",
        dataset_version_id="dataset",
        split_configuration={},
        artifact_path=str(artifact_path),
        artifact_checksum=manifest["manifest_checksum"],
        configuration={},
        training_started_at=timestamp,
        training_completed_at=timestamp,
        training_status=TrainingStatus.COMPLETED,
        training_event_count=1,
        training_user_count=1,
        training_item_count=1,
        schema_version="recommendation-v1",
        code_version="test",
        created_at=timestamp,
    )
    evaluation = EvaluationResult(
        evaluation_id="evaluation",
        model_version_id=model.model_version_id,
        dataset_version_id="dataset",
        evaluated_split="validation",
        metric_name="precision",
        metric_k=5,
        metric_value=Decimal("0.5"),
        user_segment="all",
        sample_size=1,
        evaluation_configuration={"eligibility": {}},
        evaluated_at=timestamp,
    )
    repository = FakeRepository(model, evaluation)
    monkeypatch.setattr(routes, "RecommendationRepository", lambda _session: repository)
    session = cast(AsyncSession, object())

    assert (await routes.list_models(session))[0]["model_version_id"] == "model-version"
    assert (await routes.get_model("model-version", session))["dataset_version_id"] == "dataset"
    assert (await routes.model_metrics("model-version", session))[0]["value"] == 0.5
    assert len(await routes.evaluations(session)) == 1
    assert len(await routes.compare_evaluations(session)) == 1
    inspected = await routes.inspect_recommendations("model-version", "cold", 1, session)
    assert inspected["recommendations"][0].item_id == "item"

    original_state = (artifact_path / "model.pkl").read_bytes()
    (artifact_path / "model.pkl").write_bytes(b"corrupt")
    with pytest.raises(HTTPException) as error:
        await routes.inspect_recommendations("model-version", "cold", 1, session)
    assert error.value.status_code == 409

    (artifact_path / "model.pkl").write_bytes(original_state)
    model.artifact_checksum = "wrong"
    with pytest.raises(HTTPException, match="manifest checksum"):
        await routes.inspect_recommendations("model-version", "cold", 1, session)

    manifest_path = artifact_path / "manifest.json"
    changed_manifest = json.loads(manifest_path.read_text())
    changed_manifest["dataset_version_id"] = "other-dataset"
    manifest_path.write_text(json.dumps(changed_manifest, sort_keys=True, indent=2) + "\n")
    model.artifact_checksum = sha256_file(manifest_path)
    with pytest.raises(HTTPException, match="dataset version"):
        await routes.inspect_recommendations("model-version", "cold", 1, session)

    model.training_status = TrainingStatus.FAILED
    with pytest.raises(HTTPException, match="unavailable"):
        await routes.inspect_recommendations("model-version", "cold", 1, session)

    with pytest.raises(HTTPException) as missing:
        await routes.get_model("missing", session)
    assert missing.value.status_code == 404

"""Manually verifiable regression tests for final Milestone 8 blockers."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from nudgeiq.models.operations import ShadowRun
from nudgeiq.monitoring.advanced import (
    experiment_integrity_metrics,
    popularity_band_metrics,
    replay_integrity_metrics,
    retrieval_source_metrics,
)
from nudgeiq.monitoring.drift import missingness_change, numeric_wasserstein_distance
from nudgeiq.monitoring.reference_profiles import compare_reference_profiles
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.monitoring.snapshots import exact_feature_snapshot
from nudgeiq.pipelines.promotion import evaluate_promotion_gates
from nudgeiq.pipelines.registry_reconciliation import reconcile_registry
from nudgeiq.recommendation.artifacts import ArtifactError, sha256_file
from nudgeiq.shadow.service import (
    ShadowRetentionPolicy,
    cleanup_shadow_artifacts,
    load_shadow_artifact,
)


def row(**values: Any) -> SimpleNamespace:
    return SimpleNamespace(**values)


def test_supplemental_numeric_drift_and_missingness_are_manual() -> None:
    assert numeric_wasserstein_distance([0.0, 1.0], [1.0, 2.0]) == pytest.approx(1.0)
    assert numeric_wasserstein_distance([], [1.0]) is None
    assert missingness_change([1, None], [None, None]) == (0.5, 1.0, 0.5, 1.0)
    assert missingness_change([], [1]) == (None, None, None, None)


def test_exact_feature_snapshot_preserves_model_order_and_blocks_hidden_truth() -> None:
    at = datetime(2026, 1, 1, tzinfo=UTC)
    snapshot = exact_feature_snapshot(
        request_id="request",
        model_version_id="ranker",
        entity_id="item",
        feature_set_version="features-v1",
        feature_registry_version="registry-v1",
        feature_order=("a", "b"),
        features={"a": 1.0, "b": None},
        prediction_timestamp=at,
        source="live",
    )
    assert snapshot["feature_order"] == ["a", "b"]
    assert snapshot["feature_types"] == {"a": "float", "b": "null"}
    assert snapshot["missing_indicators"] == {"a": False, "b": True}
    assert len(snapshot["snapshot_checksum"]) == 64
    with pytest.raises(ValueError, match="order"):
        exact_feature_snapshot(
            request_id="request",
            model_version_id="ranker",
            entity_id="item",
            feature_set_version="features-v1",
            feature_registry_version="registry-v1",
            feature_order=("a", "b"),
            features={"b": 1.0, "a": 2.0},
            prediction_timestamp=at,
            source="live",
        )
    with pytest.raises(ValueError, match="prohibited"):
        exact_feature_snapshot(
            request_id="request",
            model_version_id="uplift",
            entity_id="item",
            feature_set_version="features-v1",
            feature_registry_version="registry-v1",
            feature_order=("tau_true",),
            features={"tau_true": 0.1},
            prediction_timestamp=at,
            source="live",
        )


def test_popularity_band_candidate_recall_uses_persisted_candidates() -> None:
    shown = datetime(2026, 1, 1, tzinfo=UTC)
    data = {
        "requests": [
            row(
                recommendation_request_id="r",
                retrieval_configuration_id="cfg",
                created_at=shown,
            )
        ],
        "popularity_profiles": {
            "cfg": {
                "profile_version": "train-popularity:dataset",
                "training_counts": {"head": 8, "mid": 2, "tail": 1},
            }
        },
        "candidates": [
            row(
                recommendation_request_id="r",
                retrieval_configuration_id="cfg",
                item_id="tail",
                popularity_profile_version="train-popularity:dataset",
                popularity_band="long_tail",
            )
        ],
        "impressions": [],
        "events": [
            row(
                recommendation_request_id="r",
                impression_id=None,
                item_id="tail",
                event_type="purchase",
                event_timestamp=shown + timedelta(minutes=1),
            )
        ],
    }
    metrics = {
        item.name: item
        for item in popularity_band_metrics(
            data,
            {
                "window_start": shown.isoformat(),
                "window_end": (shown + timedelta(hours=1)).isoformat(),
            },
        )
    }
    assert metrics["popularity_band.long_tail.candidate_recall"].value == 1
    assert metrics["popularity_band.long_tail.ranking_recall"].value == 0


def test_promotion_supports_shadow_manual_and_insufficient_states() -> None:
    metric = {"ndcg": {"mode": "min", "threshold": 0.2}}
    assert (
        evaluate_promotion_gates("ranking", {}, {}, metric, artifact_valid=True)[0]
        == "insufficient_data"
    )
    assert (
        evaluate_promotion_gates(
            "ranking",
            {"ndcg": 0.3},
            {},
            {**metric, "_decision": {"shadow_required": True}},
            artifact_valid=True,
        )[0]
        == "shadow_only"
    )
    assert (
        evaluate_promotion_gates(
            "ranking",
            {"ndcg": 0.3},
            {},
            {**metric, "_decision": {"manual_review_required": True}},
            artifact_valid=True,
        )[0]
        == "manual_review"
    )


def test_reference_comparison_rejects_schema_and_type_changes() -> None:
    active = {
        "reference_profile_id": "active",
        "sample_size": 10,
        "features": {"price": {"type": "numeric", "count": 10, "missing_count": 0}},
    }
    candidate = {
        "reference_profile_id": "candidate",
        "sample_size": 8,
        "features": {"price": {"type": "categorical", "count": 8, "missing_count": 1}},
    }
    comparison = compare_reference_profiles(candidate, active)
    assert comparison["schema_differences"]["type_mismatches"] == ["price"]
    assert comparison["approval_recommendation"] == "manual_review"


def test_source_failure_zero_output_versions_and_unique_relevance() -> None:
    shown = datetime(2026, 1, 1, tzinfo=UTC)
    data = {
        "requests": [
            row(
                recommendation_request_id="r",
                retrieval_configuration_id="cfg",
                context={"retrieval_source_failures": ["category"]},
            )
        ],
        "impressions": [
            row(
                impression_id="i",
                recommendation_request_id="r",
                item_id="x",
                rank=1,
                retrieval_sources=["als"],
                source_ranks={"als": 1},
                provenance={"source_model_versions": {"als": "als-v1"}},
                displayed_at=shown,
            )
        ],
        "events": [
            row(
                impression_id="i",
                recommendation_request_id="r",
                item_id="x",
                event_type="purchase",
                event_timestamp=shown + timedelta(minutes=1),
            )
        ],
    }
    metrics = {
        item.name: item for item in retrieval_source_metrics(data, {"sources": ["als", "category"]})
    }
    assert metrics["retrieval_source.category.failure_count"].value == 1
    assert metrics["retrieval_source.category.candidates"].value == 0
    assert metrics["retrieval_source.als.candidate_recall"].value == 1
    assert metrics["retrieval_source.als.unique_relevant_recovered"].value == 1
    assert metrics["retrieval_source.als.model_version_usage.als-v1"].value == 1
    assert metrics["retrieval_configuration.usage.cfg"].value == 1


def test_missing_popularity_profile_and_invalid_integrity_are_explicit() -> None:
    missing = popularity_band_metrics({"requests": [], "popularity_profiles": {}}, {})
    assert missing[0].status == "insufficient_data"
    assignment = row(assignment_id="a", user_id="u", variant_id="v", assigned_at=datetime.now(UTC))
    request = row(
        recommendation_request_id="r",
        experiment_id="e",
        assignment_id=None,
        variant_id="v",
        returned_count=1,
        context={"mutual_exclusion_conflict": True},
    )
    metrics = {
        item.name: item
        for item in experiment_integrity_metrics(
            {
                "assignments": [assignment],
                "requests": [request],
                "variants": [],
                "impressions": [],
                "promotions": [],
                "experiment": None,
            },
            {"minimum_sample_size": 10},
        )
    }
    assert metrics["experiment_integrity.mutual_exclusion_conflict"].severity == "critical"
    assert metrics["experiment_integrity.suitable_for_analysis"].status == "invalid_for_analysis"


def test_replay_checksum_and_reconciliation_control_suitability(tmp_path: Path) -> None:
    replay = row(
        processed_event_count=1,
        failed_event_count=0,
        checkpoint={},
        status="completed",
        artifact_path=str(tmp_path / "missing"),
        artifact_checksum="0" * 64,
        experiment_id="e",
        dataset_version_id="d",
    )
    metrics = {
        item.name: item
        for item in replay_integrity_metrics(
            {"events_ingestion_order": [], "requests": [], "replay": replay},
            {"source_event_count": 2, "dataset_version_id": "d"},
        )
    }
    assert metrics["replay_integrity.artifact_checksum_failures"].value == 1
    assert metrics["replay_integrity.suitable_for_analysis"].value == 0


def _shadow_artifact(path: Path, run_id: str) -> SimpleNamespace:
    path.mkdir(parents=True)
    summary = path / "summary.json"
    report = path / "report.md"
    summary.write_text(json.dumps({"shadow_run_id": run_id}) + "\n")
    report.write_text("shadow\n")
    manifest = path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {"files": {"summary.json": sha256_file(summary), "report.md": sha256_file(report)}}
        )
        + "\n"
    )
    return row(
        shadow_run_id=run_id,
        artifact_path=str(path),
        artifact_checksum=sha256_file(manifest),
        status="completed",
        metrics={},
        generated_at=datetime.now(UTC) - timedelta(days=10),
    )


@pytest.mark.asyncio
async def test_shadow_reads_verify_and_retention_is_bounded(tmp_path: Path) -> None:
    root = tmp_path / "shadow"
    run = _shadow_artifact(root / "run", "run")
    assert load_shadow_artifact(cast(ShadowRun, run), root)["shadow_run_id"] == "run"
    (root / "run" / "summary.json").write_text("corrupt")
    with pytest.raises(ArtifactError, match="checksum"):
        load_shadow_artifact(cast(ShadowRun, run), root)
    run = _shadow_artifact(root / "old", "old")

    class Repository:
        committed = False

        async def list_shadows(self) -> list[Any]:
            return [run]

        async def commit(self) -> None:
            self.committed = True

    repository = Repository()
    dry = await cleanup_shadow_artifacts(
        cast(MonitoringRepository, repository),
        root,
        ShadowRetentionPolicy(maximum_age_days=1),
        dry_run=True,
    )
    assert dry["reclaimed_bytes"] > 0 and (root / "old").exists()
    result = await cleanup_shadow_artifacts(
        cast(MonitoringRepository, repository),
        root,
        ShadowRetentionPolicy(maximum_age_days=1),
        dry_run=False,
    )
    assert result["reclaimed_bytes"] > 0 and not (root / "old").exists()
    assert run.artifact_path is None and repository.committed


@pytest.mark.asyncio
async def test_shadow_retention_keeps_newest_registered_artifacts_only(tmp_path: Path) -> None:
    root = tmp_path / "shadow"
    newest = _shadow_artifact(root / "newest", "newest")
    older = _shadow_artifact(root / "older", "older")
    oldest = _shadow_artifact(root / "oldest", "oldest")
    newest.generated_at = datetime.now(UTC)
    older.generated_at = datetime.now(UTC) - timedelta(minutes=1)
    oldest.generated_at = datetime.now(UTC) - timedelta(minutes=2)
    unregistered = root / "unregistered"
    unregistered.mkdir()
    (unregistered / "payload.json").write_text("{}")

    class Repository:
        async def list_shadows(self) -> list[Any]:
            return [oldest, newest, older]

        async def commit(self) -> None:
            return None

    result = await cleanup_shadow_artifacts(
        cast(MonitoringRepository, Repository()),
        root,
        ShadowRetentionPolicy(
            maximum_age_days=30,
            maximum_execution_count=2,
            maximum_total_bytes=1_000_000,
        ),
        dry_run=False,
    )
    assert [action["shadow_run_id"] for action in result["actions"]] == ["oldest"]
    assert (root / "newest").exists()
    assert (root / "older").exists()
    assert not (root / "oldest").exists()
    assert unregistered.exists()


@pytest.mark.asyncio
async def test_registry_reconciliation_is_report_first_and_test_scoped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    test_model = row(
        model_version_id="test-model",
        artifact_path=str(tmp_path / "pytest-expired"),
        training_status="completed",
        error_message=None,
    )
    production_model = row(
        model_version_id="production-model",
        artifact_path=str(tmp_path / "missing-production"),
        training_status="completed",
        error_message=None,
    )

    class Models:
        committed = False

        async def list_models(self) -> list[Any]:
            return [test_model, production_model]

        async def commit(self) -> None:
            self.committed = True

    class Client:
        deleted: list[str] = []

        def search_model_versions(self, query: str) -> list[Any]:
            assert "registry" in query
            return [row(version="1", run_id="run-test"), row(version="2", run_id="run-orphan")]

        def get_registered_model(self, name: str) -> Any:
            return row(aliases={"candidate": "2"})

        def get_run(self, run_id: str) -> Any:
            tags = {"nudgeiq_model_version": "test-model"} if run_id == "run-test" else {}
            return row(data=row(tags=tags))

        def delete_model_version(self, name: str, version: str) -> None:
            self.deleted.append(version)

    client = Client()
    monkeypatch.setattr("nudgeiq.pipelines.registry_reconciliation.MlflowClient", lambda _: client)
    models = Models()
    report = await reconcile_registry(
        cast(Any, models), tracking_uri="unused", registered_model="registry"
    )
    assert report["cleanup_applied"] is False
    assert report["postgresql"]["test-model"]["classification"] == "expired_test_record"
    assert report["mlflow"][1]["classification"] == "stale_alias"
    with pytest.raises(ValueError, match="confirmation"):
        await reconcile_registry(
            cast(Any, models),
            tracking_uri="unused",
            registered_model="registry",
            cleanup_test_records=True,
        )
    cleaned = await reconcile_registry(
        cast(Any, models),
        tracking_uri="unused",
        registered_model="registry",
        cleanup_test_records=True,
        confirmed=True,
    )
    assert cleaned["cleanup_applied"] is True
    assert test_model.training_status.value == "failed"
    assert models.committed

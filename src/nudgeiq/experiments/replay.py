"""Chronological, checkpointed replay through the real serving and event paths."""

import json
import time
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from nudgeiq.experiments.schemas import OnlineEventPayload, ReplayConfiguration
from nudgeiq.experiments.service import (
    analyze_experiment,
    ingest_event,
    serve_recommendations,
)
from nudgeiq.models.experiments import ReplayRun, ReplayStatus
from nudgeiq.monitoring.prometheus import record_operation
from nudgeiq.recommendation.artifacts import sha256_file
from nudgeiq.repositories.experiments import ExperimentRepository
from nudgeiq.repositories.recommendation import RecommendationRepository


def replay_run_id(
    dataset_version_id: str, experiment_id: str, configuration: ReplayConfiguration
) -> str:
    payload = json.dumps(
        {
            "dataset": dataset_version_id,
            "experiment": experiment_id,
            "configuration": configuration.model_dump(mode="json"),
            "schema": "replay-v1",
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return "replay-" + sha256(payload.encode()).hexdigest()[:20]


def should_trigger_request(
    event_type: str,
    event_timestamp: datetime,
    previous_request_timestamp: datetime | None,
    configuration: ReplayConfiguration,
) -> bool:
    if event_type not in configuration.trigger_event_types:
        return False
    if previous_request_timestamp is None:
        return True
    return (
        event_timestamp - previous_request_timestamp
    ).total_seconds() >= configuration.minimum_request_interval_seconds


async def create_replay_run(
    repository: ExperimentRepository,
    *,
    dataset_version_id: str,
    experiment_id: str,
    configuration: ReplayConfiguration,
    artifact_root: Path,
) -> ReplayRun:
    identifier = replay_run_id(dataset_version_id, experiment_id, configuration)
    existing = await repository.get_replay(identifier)
    if existing:
        return existing
    run = ReplayRun(
        replay_run_id=identifier,
        dataset_version_id=dataset_version_id,
        experiment_id=experiment_id,
        status=ReplayStatus.PENDING,
        configuration={
            **configuration.model_dump(mode="json"),
            "artifact_root": str(artifact_root),
            "result_semantics": "observational replay; not causal evidence",
            "schema_version": "replay-v1",
            "code_version": "unknown",
        },
        processed_event_count=0,
        failed_event_count=0,
        request_count=0,
        checkpoint={},
    )
    await repository.add_replay(run)
    await repository.commit()
    return run


async def execute_replay(
    repository: ExperimentRepository,
    recommendation_repository: RecommendationRepository,
    run: ReplayRun,
    *,
    environment: str,
) -> ReplayRun:
    if run.status is ReplayStatus.CANCELLED:
        raise ValueError("cancelled replay cannot be resumed")
    if run.status is ReplayStatus.COMPLETED:
        return run
    configuration = ReplayConfiguration(
        **{
            key: value
            for key, value in run.configuration.items()
            if key in ReplayConfiguration.model_fields
        }
    )
    run.status = ReplayStatus.RUNNING
    run.started_at = run.started_at or datetime.now(UTC)
    await repository.commit()
    began = time.perf_counter()
    previous_requests: dict[str, datetime] = {
        key: datetime.fromisoformat(value)
        for key, value in run.checkpoint.get("previous_requests", {}).items()
    }
    latest_request_ids: dict[str, str] = dict(run.checkpoint.get("latest_request_ids", {}))
    try:
        events = await repository.source_events(
            run.dataset_version_id,
            run.source_start,
            run.source_end,
            run.last_event_timestamp,
            run.last_event_id,
        )
        for source in events:
            if run.status is ReplayStatus.CANCELLED:
                break
            request_id = latest_request_ids.get(source.user_id)
            if should_trigger_request(
                source.event_type.value,
                source.event_timestamp,
                previous_requests.get(source.user_id),
                configuration,
            ):
                served = await serve_recommendations(
                    repository,
                    recommendation_repository,
                    experiment_id_value=run.experiment_id,
                    user_id=source.user_id,
                    limit=10,
                    environment=environment,
                    context={
                        "session_id": source.session_id,
                        "replay_run_id": run.replay_run_id,
                        "historical_event_time": source.event_timestamp.isoformat(),
                    },
                    idempotency_key=f"{run.replay_run_id}:request:{source.event_id}",
                    event_time=source.event_timestamp,
                )
                request_id = served.request_id
                latest_request_ids[source.user_id] = served.request_id
                previous_requests[source.user_id] = source.event_timestamp
                run.request_count += 1
            if source.event_type.value == "rating":
                run.failed_event_count += 1
            else:
                payload = OnlineEventPayload(
                    event_id=f"{run.replay_run_id}:{source.event_id}",
                    user_id=source.user_id,
                    item_id=source.item_id,
                    event_type=source.event_type.value,
                    timestamp=source.event_timestamp,
                    session_id=source.session_id,
                    recommendation_request_id=request_id,
                    metadata={
                        "source_event_id": source.event_id,
                        "replay_observational": True,
                        "not_caused_by_recommendation": True,
                    },
                )
                try:
                    await ingest_event(
                        repository,
                        payload,
                        now=source.event_timestamp,
                        replay_run_id=run.replay_run_id,
                    )
                except (ValueError, LookupError):
                    run.failed_event_count += 1
            run.processed_event_count += 1
            run.last_event_id = source.event_id
            run.last_event_timestamp = source.event_timestamp
            run.checkpoint = {
                "previous_requests": {
                    key: value.isoformat() for key, value in previous_requests.items()
                },
                "latest_request_ids": latest_request_ids,
            }
            if run.processed_event_count % configuration.batch_size == 0:
                await repository.commit()
        elapsed = max(time.perf_counter() - began, 1e-9)
        run.status = (
            ReplayStatus.COMPLETED_WITH_ERRORS if run.failed_event_count else ReplayStatus.COMPLETED
        )
        run.completed_at = datetime.now(UTC)
        run.checkpoint = {
            **run.checkpoint,
            "runtime_seconds": elapsed,
            "events_per_second": run.processed_event_count / elapsed,
            "requests_per_second": run.request_count / elapsed,
        }
        artifact_root = Path(str(run.configuration["artifact_root"]))
        destination = artifact_root / run.replay_run_id
        destination.mkdir(parents=True, exist_ok=True)
        summary = {
            "replay_run_id": run.replay_run_id,
            "dataset_version_id": run.dataset_version_id,
            "experiment_id": run.experiment_id,
            "status": run.status.value,
            "processed_event_count": run.processed_event_count,
            "failed_event_count": run.failed_event_count,
            "request_count": run.request_count,
            "checkpoint": run.checkpoint,
            "configuration": run.configuration,
            "result_semantics": "observational replay; not causal evidence",
        }
        summary_path = destination / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        manifest_path = destination / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "artifact_schema_version": "replay-v1",
                    "files": {"summary.json": sha256_file(summary_path)},
                    "dataset_version_id": run.dataset_version_id,
                    "experiment_id": run.experiment_id,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        run.artifact_path = str(destination)
        run.artifact_checksum = sha256_file(manifest_path)
        await repository.commit()
        record_operation("replay_run", run.status.value)
        return run
    except Exception as error:
        await repository.rollback()
        run.status = ReplayStatus.FAILED
        run.error_message = str(error)[:2000]
        run.completed_at = datetime.now(UTC)
        await repository.commit()
        record_operation("replay_run", "failed")
        raise


async def analyze_replay(
    repository: ExperimentRepository, run: ReplayRun, artifact_root: Path
) -> Any:
    if run.status is not ReplayStatus.COMPLETED:
        raise ValueError("only a completed replay is suitable for experiment analysis")
    if not run.artifact_path or not run.artifact_checksum:
        raise ValueError("replay analysis requires a checksummed replay artifact")
    manifest = Path(run.artifact_path) / "manifest.json"
    if not manifest.is_file() or sha256_file(manifest) != run.artifact_checksum:
        raise ValueError("replay artifact checksum verification failed")
    if run.processed_event_count + run.failed_event_count != int(
        run.checkpoint.get("source_event_count", run.processed_event_count + run.failed_event_count)
    ):
        raise ValueError("replay source-event reconciliation failed")
    return await analyze_experiment(
        repository, run.experiment_id, artifact_root=artifact_root, replay=True
    )

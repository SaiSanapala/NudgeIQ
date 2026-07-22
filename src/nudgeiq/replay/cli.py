"""Checkpointed historical replay command line interface."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, cast

from nudgeiq.database.session import Database
from nudgeiq.experiments.replay import analyze_replay, create_replay_run, execute_replay
from nudgeiq.experiments.schemas import ReplayConfiguration
from nudgeiq.models.experiments import ReplayStatus
from nudgeiq.repositories.experiments import ExperimentRepository
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.settings import get_settings


def _summary(run: Any) -> dict[str, Any]:
    return {
        "replay_run_id": run.replay_run_id,
        "status": run.status,
        "processed_event_count": run.processed_event_count,
        "failed_event_count": run.failed_event_count,
        "request_count": run.request_count,
        "checkpoint": run.checkpoint,
        "result_semantics": "observational replay; not causal evidence",
    }


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    settings = get_settings()
    database = Database(settings.database_url)
    try:
        async with database.session_factory() as session:
            repository = ExperimentRepository(session)
            recommendations = RecommendationRepository(session)
            if args.command == "start":
                run = await create_replay_run(
                    repository,
                    dataset_version_id=args.dataset_version_id,
                    experiment_id=args.experiment_id,
                    configuration=ReplayConfiguration(
                        trigger_event_types=tuple(args.trigger_event_type),
                        minimum_request_interval_seconds=args.minimum_request_interval_seconds,
                        batch_size=args.batch_size,
                    ),
                    artifact_root=Path(args.artifact_root),
                )
                return _summary(
                    await execute_replay(
                        repository, recommendations, run, environment=settings.environment
                    )
                )
            fetched_run = await repository.get_replay(args.replay_run_id)
            if fetched_run is None:
                raise ValueError("replay run not found")
            if args.command == "resume":
                fetched_run = await execute_replay(
                    repository, recommendations, fetched_run, environment=settings.environment
                )
            elif args.command == "cancel":
                if fetched_run.status not in {
                    ReplayStatus.PENDING,
                    ReplayStatus.RUNNING,
                    ReplayStatus.FAILED,
                }:
                    raise ValueError("replay status cannot be cancelled")
                fetched_run.status = ReplayStatus.CANCELLED
                await repository.commit()
            elif args.command == "analyze":
                analysis = await analyze_replay(repository, fetched_run, Path(args.artifact_root))
                return cast(dict[str, Any], analysis.summary)
            return _summary(fetched_run)
    finally:
        await database.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m nudgeiq.replay.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start")
    start.add_argument("dataset_version_id")
    start.add_argument("experiment_id")
    start.add_argument("--trigger-event-type", action="append", default=["view"])
    start.add_argument("--minimum-request-interval-seconds", type=int, default=1800)
    start.add_argument("--batch-size", type=int, default=500)
    start.add_argument("--artifact-root", default="artifacts/replay")
    for name in ("resume", "status", "cancel", "analyze"):
        command = commands.add_parser(name)
        command.add_argument("replay_run_id")
        if name == "analyze":
            command.add_argument("--artifact-root", default="artifacts/experiments")
    args = parser.parse_args()
    try:
        print(json.dumps(asyncio.run(_run(args)), indent=2, default=str))
    except Exception as error:
        print(f"replay command failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()

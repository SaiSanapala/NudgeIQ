"""Experiment lifecycle and analysis command line interface."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from nudgeiq.database.session import Database
from nudgeiq.experiments.schemas import ExperimentConfiguration
from nudgeiq.experiments.service import (
    analyze_experiment,
    assign_user,
    create_experiment,
    transition_experiment,
    validate_experiment_artifacts,
)
from nudgeiq.models.experiments import ExperimentStatus
from nudgeiq.repositories.experiments import ExperimentRepository
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.settings import get_settings


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    settings = get_settings()
    database = Database(settings.database_url)
    try:
        async with database.session_factory() as session:
            repository = ExperimentRepository(session)
            recommendation_repository = RecommendationRepository(session)
            if args.command == "create":
                config = ExperimentConfiguration.model_validate_json(Path(args.config).read_text())
                return {
                    "experiment": (
                        await create_experiment(repository, recommendation_repository, config)
                    ).experiment_id
                }
            if args.command == "validate":
                return await validate_experiment_artifacts(
                    repository, recommendation_repository, args.experiment_id
                )
            if args.command in {"activate", "pause", "complete"}:
                target = {
                    "activate": ExperimentStatus.ACTIVE,
                    "pause": ExperimentStatus.PAUSED,
                    "complete": ExperimentStatus.COMPLETED,
                }[args.command]
                record = await transition_experiment(
                    repository, recommendation_repository, args.experiment_id, target
                )
                return {"experiment_id": record.experiment_id, "status": record.status}
            if args.command == "assign":
                assignment = await assign_user(
                    repository,
                    args.experiment_id,
                    args.user_id,
                    environment=settings.environment,
                )
                return {
                    "assignment_id": assignment.assignment_id,
                    "variant_id": assignment.variant_id,
                    "bucket": assignment.bucket,
                }
            if args.command == "analyze":
                analysis = await analyze_experiment(
                    repository,
                    args.experiment_id,
                    artifact_root=Path(args.artifact_root),
                )
                return analysis.summary
            if args.command == "inspect-user":
                inspected_assignment = await repository.get_assignment(
                    args.experiment_id, args.user_id
                )
                if inspected_assignment is None:
                    raise ValueError("assignment not found")
                return {
                    "assignment_id": inspected_assignment.assignment_id,
                    "variant_id": inspected_assignment.variant_id,
                    "bucket": inspected_assignment.bucket,
                    "eligibility_snapshot": inspected_assignment.eligibility_snapshot,
                }
            raise ValueError("unknown experiment command")
    finally:
        await database.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m nudgeiq.experiments.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create")
    create.add_argument("--config", required=True)
    for name in ("validate", "activate", "pause", "complete"):
        command = commands.add_parser(name)
        command.add_argument("experiment_id")
    assign = commands.add_parser("assign")
    assign.add_argument("experiment_id")
    assign.add_argument("user_id")
    analyze = commands.add_parser("analyze")
    analyze.add_argument("experiment_id")
    analyze.add_argument("--artifact-root", default="artifacts/experiments")
    inspect = commands.add_parser("inspect-user")
    inspect.add_argument("experiment_id")
    inspect.add_argument("user_id")
    args = parser.parse_args()
    try:
        print(json.dumps(asyncio.run(_run(args)), indent=2, default=str))
    except Exception as error:
        print(f"experiment command failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()

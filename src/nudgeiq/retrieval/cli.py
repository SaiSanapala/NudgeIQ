"""Commands for creating and inspecting bounded offline candidate pools."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from nudgeiq.database.session import Database
from nudgeiq.models.data import SplitName
from nudgeiq.recommendation.schemas import EligibilityPolicy
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.retrieval.service import (
    create_retrieval_configuration,
    evaluate_persisted_retrieval,
    load_generator,
    run_retrieval_ablations,
)
from nudgeiq.settings import get_settings


def _policy(args: argparse.Namespace) -> EligibilityPolicy:
    return EligibilityPolicy(
        exclude_inactive=not args.include_inactive,
        exclude_purchased=not args.include_prior_purchases,
        exclude_all_interacted=args.exclude_prior_interactions,
        exclusions=frozenset(args.exclude_item),
    )


async def _create(args: argparse.Namespace) -> None:
    database = Database(get_settings().database_url)
    try:
        async with database.session_factory() as session:
            record = await create_retrieval_configuration(
                RecommendationRepository(session),
                name=args.name,
                dataset_version_id=args.dataset_version_id,
                source_model_versions=json.loads(args.sources),
                budgets=json.loads(args.budgets),
                artifact_root=Path(args.artifact_root),
                eligibility=_policy(args),
            )
        print(
            json.dumps(
                {
                    "retrieval_configuration_id": record.retrieval_configuration_id,
                    "status": record.status,
                }
            )
        )
    finally:
        await database.dispose()


async def _inspect(args: argparse.Namespace) -> None:
    database = Database(get_settings().database_url)
    try:
        async with database.session_factory() as session:
            record, generator = await load_generator(
                RecommendationRepository(session), args.retrieval_configuration_id
            )
            summary = generator.generate(args.user_id, args.limit, _policy(args))
        print(
            json.dumps(
                {
                    "retrieval_configuration_id": record.retrieval_configuration_id,
                    "candidates": [item.__dict__ for item in summary.candidates],
                },
                default=str,
            )
        )
    finally:
        await database.dispose()


async def _evaluate(args: argparse.Namespace) -> None:
    database = Database(get_settings().database_url)
    try:
        async with database.session_factory() as session:
            report = await evaluate_persisted_retrieval(
                RecommendationRepository(session),
                args.retrieval_configuration_id,
                SplitName(args.split),
                _policy(args),
                args.mode,
            )
        print(json.dumps(report, sort_keys=True))
    finally:
        await database.dispose()


async def _ablations(args: argparse.Namespace) -> None:
    if args.split != "validation":
        raise ValueError("retrieval ablation selection is validation-only")
    database = Database(get_settings().database_url)
    try:
        async with database.session_factory() as session:
            summary = await run_retrieval_ablations(
                RecommendationRepository(session),
                dataset_version_id=args.dataset_version_id,
                source_model_versions=json.loads(args.sources),
                budgets=json.loads(args.budgets),
                artifact_root=Path(args.artifact_root),
                policy=_policy(args),
            )
        print(
            json.dumps(
                {"run_id": summary["run_id"], "selected": summary["selected_configuration"]},
                sort_keys=True,
            )
        )
    finally:
        await database.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m nudgeiq.retrieval.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("generate-candidates")
    create.add_argument("dataset_version_id")
    create.add_argument("--name", default="unified-retrieval")
    create.add_argument("--sources", required=True, help='JSON object: {"als":"model-version"}')
    create.add_argument("--budgets", required=True, help='JSON object: {"als":50}')
    create.add_argument("--artifact-root", default="artifacts/retrieval")
    inspect = commands.add_parser("inspect-user")
    inspect.add_argument("retrieval_configuration_id")
    inspect.add_argument("user_id")
    inspect.add_argument("--limit", type=int, default=100)
    evaluate = commands.add_parser("evaluate-candidates")
    evaluate.add_argument("retrieval_configuration_id")
    evaluate.add_argument("--split", choices=["validation", "test"], required=True)
    evaluate.add_argument("--mode", choices=["purchase", "engagement"], default="purchase")
    ablate = commands.add_parser("run-ablations")
    ablate.add_argument("dataset_version_id")
    ablate.add_argument("--split", choices=["validation"], default="validation")
    ablate.add_argument("--sources", required=True)
    ablate.add_argument("--budgets", required=True)
    ablate.add_argument("--artifact-root", default="artifacts/retrieval/ablations")
    for command in (create, inspect, evaluate, ablate):
        command.add_argument("--include-inactive", action="store_true")
        command.add_argument("--include-prior-purchases", action="store_true")
        command.add_argument("--exclude-prior-interactions", action="store_true")
        command.add_argument("--exclude-item", action="append", default=[])
    args = parser.parse_args()
    try:
        if args.command == "generate-candidates":
            asyncio.run(_create(args))
        elif args.command == "inspect-user":
            asyncio.run(_inspect(args))
        elif args.command == "run-ablations":
            asyncio.run(_ablations(args))
        else:
            asyncio.run(_evaluate(args))
    except Exception as error:
        print(f"retrieval command failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()

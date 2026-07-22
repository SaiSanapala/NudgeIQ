"""CLI for split-safe baseline model training and local inspection."""

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from nudgeiq.database.session import Database
from nudgeiq.models.data import SplitName
from nudgeiq.recommendation.artifacts import load_model
from nudgeiq.recommendation.schemas import EligibilityPolicy
from nudgeiq.recommendation.service import (
    evaluate_persisted_model,
    train_from_persisted_split,
    tune_als_from_persisted_split,
)
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.settings import get_settings


async def _train(args: argparse.Namespace, kind: str) -> None:
    database = Database(get_settings().database_url)
    try:
        configuration = json.loads(args.configuration)
        eligibility_configuration = json.loads(args.eligibility_configuration)
        if not isinstance(configuration, dict) or not isinstance(eligibility_configuration, dict):
            raise ValueError("training and eligibility configuration must be JSON objects")
        async with database.session_factory() as session:
            record = await train_from_persisted_split(
                RecommendationRepository(session),
                kind=kind,  # type: ignore[arg-type]
                dataset_version_id=args.dataset_version_id,
                configuration=configuration,
                artifact_root=Path(args.artifact_root),
                cutoff=datetime.fromisoformat(args.cutoff) if args.cutoff else None,
                eligibility_configuration=eligibility_configuration,
            )
        print(
            json.dumps(
                {"model_version_id": record.model_version_id, "status": record.training_status}
            )
        )
    finally:
        await database.dispose()


async def _evaluate(args: argparse.Namespace) -> None:
    database = Database(get_settings().database_url)
    try:
        async with database.session_factory() as session:
            results = await evaluate_persisted_model(
                RecommendationRepository(session),
                model_version_id=args.model_version_id,
                evaluated_split=SplitName(args.split),
                policy=EligibilityPolicy(
                    exclude_inactive=not args.include_inactive,
                    exclude_purchased=not args.include_prior_purchases,
                    exclude_all_interacted=args.exclude_prior_interactions,
                    exclusions=frozenset(args.exclude_item),
                ),
                relevance_mode=args.mode,
                low_history_threshold=args.low_history_threshold,
            )
            await session.commit()
        payload = [
            {
                "metric": result.metric_name,
                "k": result.metric_k,
                "value": float(result.metric_value),
                "segment": result.user_segment,
                "sample_size": result.sample_size,
                "configuration": result.evaluation_configuration,
            }
            for result in results
        ]
        output = Path(args.output_dir) / args.model_version_id / args.split
        output.mkdir(parents=True, exist_ok=True)
        (output / "metrics.json").write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        rows = [
            "# Baseline evaluation",
            "",
            "| Segment | Metric | K | Value | N |",
            "|---|---|---:|---:|---:|",
        ]
        rows.extend(
            f"| {item['segment']} | {item['metric']} | {item['k']} | "
            f"{item['value']:.8f} | {item['sample_size']} |"
            for item in payload
        )
        (output / "report.md").write_text("\n".join(rows) + "\n")
        print(
            json.dumps(
                {"result_count": len(results), "split": args.split, "report_path": str(output)}
            )
        )
    finally:
        await database.dispose()


async def _compare() -> None:
    database = Database(get_settings().database_url)
    try:
        async with database.session_factory() as session:
            results = await RecommendationRepository(session).list_evaluations()
        payload = [
            {
                "model_version_id": result.model_version_id,
                "metric": result.metric_name,
                "k": result.metric_k,
                "value": float(result.metric_value),
                "segment": result.user_segment,
                "sample_size": result.sample_size,
            }
            for result in results
        ]
        print(json.dumps(payload, sort_keys=True))
    finally:
        await database.dispose()


async def _tune(args: argparse.Namespace) -> None:
    if args.validation_split != "validation":
        raise ValueError("ALS tuning is validation-only; test is intentionally unavailable")
    import yaml  # type: ignore[import-untyped]

    search = yaml.safe_load(Path(args.config).read_text())
    if not isinstance(search, dict):
        raise ValueError("tuning configuration must be a YAML object")
    database = Database(get_settings().database_url)
    try:
        async with database.session_factory() as session:
            summary = await tune_als_from_persisted_split(
                RecommendationRepository(session),
                dataset_version_id=args.dataset_version_id,
                search=search,
                artifact_root=Path(args.artifact_root),
                policy=EligibilityPolicy(),
                maximum_trials=args.max_trials,
            )
        print(
            json.dumps(
                {"run_id": summary["run_id"], "selected": summary["selected"]}, sort_keys=True
            )
        )
    finally:
        await database.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m nudgeiq.recommendation.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("train-popularity", "train-category-popularity", "train-item-cf", "train-als"):
        item = commands.add_parser(command)
        item.add_argument("dataset_version_id")
        item.add_argument("--artifact-root", default="artifacts/models")
        item.add_argument("--configuration", default="{}")
        item.add_argument("--eligibility-configuration", default="{}")
        item.add_argument("--cutoff")
    tune = commands.add_parser("tune-als")
    tune.add_argument("dataset_version_id")
    tune.add_argument("--validation-split", default="validation", choices=["validation"])
    tune.add_argument("--config", required=True)
    tune.add_argument("--max-trials", type=int, default=12)
    tune.add_argument("--artifact-root", default="artifacts/tuning/als")
    recommend = commands.add_parser("recommend")
    recommend.add_argument("artifact_path")
    recommend.add_argument("user_id")
    recommend.add_argument("--limit", type=int, default=10)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("model_version_id")
    evaluate.add_argument("--split", choices=["validation", "test"], required=True)
    evaluate.add_argument("--mode", choices=["purchase", "engagement"], default="purchase")
    evaluate.add_argument("--include-inactive", action="store_true")
    evaluate.add_argument("--include-prior-purchases", action="store_true")
    evaluate.add_argument("--exclude-prior-interactions", action="store_true")
    evaluate.add_argument("--exclude-item", action="append", default=[])
    evaluate.add_argument("--low-history-threshold", type=int, default=5)
    evaluate.add_argument("--output-dir", default="artifacts/evaluations")
    commands.add_parser("compare")
    args = parser.parse_args()
    try:
        kinds = {
            "train-popularity": "popularity",
            "train-category-popularity": "category_popularity",
            "train-item-cf": "item_cf",
            "train-als": "matrix_factorization",
        }
        if args.command in kinds:
            asyncio.run(_train(args, kinds[args.command]))
        elif args.command == "recommend":
            model: Any
            model, manifest = load_model(args.artifact_path)
            print(
                json.dumps(
                    [item.__dict__ for item in model.recommend(args.user_id, args.limit)],
                    default=str,
                )
            )
            print(f"model_version={manifest['model_version']}")
        elif args.command == "evaluate":
            asyncio.run(_evaluate(args))
        elif args.command == "compare":
            asyncio.run(_compare())
        elif args.command == "tune-als":
            asyncio.run(_tune(args))
        else:
            raise ValueError(f"unsupported command: {args.command}")
    except Exception as error:
        print(f"recommendation command failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()

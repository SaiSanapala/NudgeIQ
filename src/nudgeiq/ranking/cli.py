"""Production CLI for versioned ranking datasets and LambdaMART models."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, cast

from nudgeiq.database.session import Database
from nudgeiq.ranking.artifacts import load_ranking_dataset
from nudgeiq.ranking.dataset import build_persisted_ranking_dataset
from nudgeiq.ranking.model import LambdaMARTRanker, RankerConfiguration
from nudgeiq.ranking.schemas import RankingDatasetConfiguration
from nudgeiq.ranking.service import evaluate_ranker, train_ranker, tune_ranker
from nudgeiq.ranking.validation import validate_ranking_dataset
from nudgeiq.recommendation.artifacts import load_model
from nudgeiq.recommendation.schemas import EligibilityPolicy
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.settings import get_settings


def _configuration(path: str | None) -> list[RankerConfiguration]:
    if path:
        payload = json.loads(Path(path).read_text())
        if not isinstance(payload, list):
            raise ValueError("ranker tuning config must be a JSON list")
        return [RankerConfiguration(**item) for item in payload]
    return [
        RankerConfiguration(n_estimators=40, learning_rate=0.05, num_leaves=15),
        RankerConfiguration(n_estimators=80, learning_rate=0.05, num_leaves=31),
        RankerConfiguration(n_estimators=60, learning_rate=0.1, num_leaves=15),
        RankerConfiguration(n_estimators=100, learning_rate=0.03, num_leaves=31),
    ]


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    database = Database(get_settings().database_url)
    try:
        async with database.session_factory() as session:
            repository = RecommendationRepository(session)
            if args.command == "build-dataset":
                record = await build_persisted_ranking_dataset(
                    repository,
                    dataset_version_id=args.dataset_version_id,
                    retrieval_configuration_id=args.retrieval_configuration_id,
                    configuration=RankingDatasetConfiguration(
                        train_history_fraction=args.train_history_fraction,
                        candidate_limit=args.candidate_limit,
                        relevance_mode=args.relevance_mode,
                        label_horizon_hours=args.label_horizon_hours,
                        eligibility=EligibilityPolicy(
                            exclude_inactive=not args.include_inactive,
                            exclude_purchased=not args.include_prior_purchases,
                            exclude_all_interacted=args.exclude_prior_interactions,
                        ),
                    ),
                    artifact_root=Path(args.artifact_root),
                )
                return {
                    "ranking_dataset_version_id": record.ranking_dataset_version_id,
                    "status": record.status,
                    "summary": record.summary,
                }
            if args.command in {"validate-dataset", "feature-report"}:
                dataset_record = await repository.get_ranking_dataset(
                    args.ranking_dataset_version_id
                )
                if dataset_record is None or not dataset_record.artifact_path:
                    raise ValueError("ranking dataset is unavailable")
                dataset, manifest = load_ranking_dataset(Path(dataset_record.artifact_path))
                counts = validate_ranking_dataset(dataset)
                return {
                    "ranking_dataset_version_id": dataset_record.ranking_dataset_version_id,
                    "counts": counts,
                    "summary": dataset_record.summary,
                    "feature_set_version": dataset.feature_set_version,
                    "feature_order": dataset.feature_order,
                    "manifest_checksum": manifest["manifest_checksum"],
                }
            if args.command == "train":
                config = RankerConfiguration(**json.loads(args.configuration))
                model_record = await train_ranker(
                    repository,
                    ranking_dataset_version_id=args.ranking_dataset_version_id,
                    configuration=config,
                    artifact_root=Path(args.artifact_root),
                )
                return {
                    "model_version_id": model_record.model_version_id,
                    "status": model_record.training_status,
                }
            if args.command == "tune":
                return await tune_ranker(
                    repository,
                    ranking_dataset_version_id=args.ranking_dataset_version_id,
                    configurations=_configuration(args.config),
                    artifact_root=Path(args.artifact_root),
                    model_artifact_root=Path(args.model_artifact_root),
                )
            if args.command == "evaluate":
                return await evaluate_ranker(
                    repository,
                    model_version_id=args.model_version_id,
                    evaluated_split=args.split,
                    output_root=Path(args.output_root),
                    low_history_threshold=args.low_history_threshold,
                )
            if args.command == "compare":
                comparison_record = await repository.get_model(args.model_version_id)
                if comparison_record is None:
                    raise ValueError("ranker model is unavailable")
                report = (
                    Path(args.output_root) / args.model_version_id / "validation" / "metrics.json"
                )
                if not report.is_file():
                    raise ValueError("ranker comparison report is unavailable; run evaluate first")
                return cast(dict[str, Any], json.loads(report.read_text()))
            if args.command == "inspect-user":
                inspection_record = await repository.get_model(args.model_version_id)
                if inspection_record is None or not inspection_record.artifact_path:
                    raise ValueError("ranker model artifact is unavailable")
                dataset_record = await repository.get_ranking_dataset(
                    inspection_record.configuration["ranking_dataset_version_id"]
                )
                if dataset_record is None or not dataset_record.artifact_path:
                    raise ValueError("ranking dataset artifact is unavailable")
                dataset, _ = load_ranking_dataset(Path(dataset_record.artifact_path))
                rows = [
                    row for row in dataset.rows_for("validation") if row.user_id == args.user_id
                ]
                if not rows:
                    raise ValueError("user has no validation ranking context")
                model, _ = load_model(inspection_record.artifact_path, LambdaMARTRanker)
                predictions = model.predict(rows)
                ordered = sorted(
                    zip(rows, predictions, strict=True),
                    key=lambda pair: (-float(pair[1]), pair[0].item_id),
                )[: args.limit]
                return {
                    "model_version_id": inspection_record.model_version_id,
                    "dataset_version_id": inspection_record.dataset_version_id,
                    "user_id": args.user_id,
                    "score_semantics": "relative ranking score; not a probability",
                    "recommendations": [
                        {
                            "item_id": row.item_id,
                            "rank": rank,
                            "score": float(score),
                            "retrieval_sources": row.retrieval_sources,
                            "source_model_versions": row.source_model_versions,
                        }
                        for rank, (row, score) in enumerate(ordered, 1)
                    ],
                }
            raise ValueError(f"unsupported ranking command: {args.command}")
    finally:
        await database.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m nudgeiq.ranking.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build-dataset")
    build.add_argument("dataset_version_id")
    build.add_argument("retrieval_configuration_id")
    build.add_argument("--artifact-root", default="artifacts/ranking/datasets")
    build.add_argument("--train-history-fraction", type=float, default=0.7)
    build.add_argument("--candidate-limit", type=int, default=200)
    build.add_argument("--relevance-mode", choices=["purchase", "engagement"], default="engagement")
    build.add_argument("--label-horizon-hours", type=int)
    build.add_argument("--include-inactive", action="store_true")
    build.add_argument("--include-prior-purchases", action="store_true")
    build.add_argument("--exclude-prior-interactions", action="store_true")
    for name in ("validate-dataset", "feature-report"):
        item = commands.add_parser(name)
        item.add_argument("ranking_dataset_version_id")
    train = commands.add_parser("train")
    train.add_argument("ranking_dataset_version_id")
    train.add_argument("--configuration", default="{}")
    train.add_argument("--artifact-root", default="artifacts/ranking/models")
    tune = commands.add_parser("tune")
    tune.add_argument("ranking_dataset_version_id")
    tune.add_argument("--config")
    tune.add_argument("--artifact-root", default="artifacts/ranking/tuning")
    tune.add_argument("--model-artifact-root", default="artifacts/ranking/models")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("model_version_id")
    evaluate.add_argument("--split", choices=["validation"], required=True)
    evaluate.add_argument("--output-root", default="artifacts/ranking/evaluations")
    evaluate.add_argument("--low-history-threshold", type=int, default=5)
    compare = commands.add_parser("compare")
    compare.add_argument("model_version_id")
    compare.add_argument("--output-root", default="artifacts/ranking/evaluations")
    inspect = commands.add_parser("inspect-user")
    inspect.add_argument("model_version_id")
    inspect.add_argument("user_id")
    inspect.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    try:
        print(json.dumps(asyncio.run(_run(args)), default=str, sort_keys=True))
    except Exception as error:
        print(f"ranking command failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()

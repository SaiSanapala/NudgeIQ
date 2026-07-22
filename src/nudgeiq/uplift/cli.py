"""Production CLI for synthetic uplift data, models, evaluation, and targeting."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from nudgeiq.database.session import Database
from nudgeiq.recommendation.artifacts import load_model
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.settings import get_settings
from nudgeiq.uplift.artifacts import load_uplift_dataset
from nudgeiq.uplift.model import UpliftModelConfiguration
from nudgeiq.uplift.policy import PolicyConfiguration
from nudgeiq.uplift.schemas import PromotionConfiguration
from nudgeiq.uplift.service import (
    build_targeting_policy,
    build_uplift_dataset,
    compare_policies,
    evaluate_uplift_model,
    train_uplift_model,
    tune_uplift_models,
)


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    database = Database(get_settings().database_url)
    try:
        async with database.session_factory() as session:
            repository = RecommendationRepository(session)
            if args.command == "simulate":
                dataset_record = await build_uplift_dataset(
                    repository,
                    dataset_version_id=args.dataset_version_id,
                    promotion=PromotionConfiguration(
                        discount_percentage=args.discount_percentage,
                        attribution_window_hours=args.attribution_window_hours,
                        assignment_probability=args.assignment_probability,
                        random_seed=args.seed,
                    ),
                    artifact_root=Path(args.artifact_root),
                )
                return {
                    "uplift_dataset_version_id": dataset_record.uplift_dataset_version_id,
                    "status": dataset_record.status,
                    "summary": dataset_record.summary,
                }
            if args.command == "validate-dataset":
                stored_dataset = await repository.get_uplift_dataset(args.uplift_dataset_version_id)
                if not stored_dataset or not stored_dataset.artifact_path:
                    raise ValueError("uplift dataset is unavailable")
                dataset, manifest = load_uplift_dataset(Path(stored_dataset.artifact_path))
                return {
                    "uplift_dataset_version_id": dataset.uplift_dataset_version_id,
                    "contexts": len(dataset.rows),
                    "feature_order": dataset.feature_order,
                    "hidden_truth_isolated": manifest["hidden_truth_isolated"],
                    "manifest_checksum": manifest["manifest_checksum"],
                }
            if args.command in {"train-two-model", "train-transformed-outcome"}:
                approach = (
                    "two_model" if args.command == "train-two-model" else "transformed_outcome"
                )
                model_record = await train_uplift_model(
                    repository,
                    uplift_dataset_version_id=args.uplift_dataset_version_id,
                    approach=approach,
                    configuration=UpliftModelConfiguration(),
                    artifact_root=Path(args.artifact_root),
                )
                return {
                    "model_version_id": model_record.model_version_id,
                    "status": model_record.training_status,
                }
            if args.command == "tune":
                return await tune_uplift_models(
                    repository,
                    uplift_dataset_version_id=args.uplift_dataset_version_id,
                    artifact_root=Path(args.artifact_root),
                    model_artifact_root=Path(args.model_artifact_root),
                )
            if args.command == "evaluate":
                return await evaluate_uplift_model(
                    repository,
                    model_version_id=args.model_version_id,
                    evaluated_split=args.split,
                    output_root=Path(args.output_root),
                )
            if args.command == "compare":
                return await compare_policies(repository, args.model_version_id)
            if args.command == "build-policy":
                policy_record = await build_targeting_policy(
                    repository,
                    model_version_id=args.model_version_id,
                    configuration=PolicyConfiguration(
                        policy_type=args.policy_type,
                        maximum_target_fraction=args.maximum_target_fraction,
                        maximum_budget=args.maximum_budget,
                    ),
                    artifact_root=Path(args.artifact_root),
                )
                return {
                    "targeting_policy_version_id": policy_record.targeting_policy_version_id,
                    "summary": policy_record.summary,
                }
            if args.command == "evaluate-policy":
                existing_policy = await repository.get_targeting_policy(args.policy_version_id)
                if not existing_policy:
                    raise ValueError("targeting policy is unavailable")
                return {
                    "targeting_policy_version_id": existing_policy.targeting_policy_version_id,
                    "metrics": existing_policy.summary,
                }
            if args.command == "inspect-context":
                uplift_model_record = await repository.get_model(args.model_version_id)
                if not uplift_model_record or not uplift_model_record.artifact_path:
                    raise ValueError("uplift model is unavailable")
                inspection_dataset = await repository.get_uplift_dataset(
                    uplift_model_record.configuration["uplift_dataset_version_id"]
                )
                if not inspection_dataset or not inspection_dataset.artifact_path:
                    raise ValueError("uplift dataset is unavailable")
                dataset, _ = load_uplift_dataset(Path(inspection_dataset.artifact_path))
                rows = tuple(row for row in dataset.rows if row.context_id == args.context_id)
                if not rows:
                    raise ValueError("promotion context is unavailable")
                model: Any
                model, _ = load_model(uplift_model_record.artifact_path)
                return {
                    "context_id": args.context_id,
                    "estimated_uplift": float(model.predict_uplift(rows)[0]),
                    "predicted_treated_purchase_probability": float(model.predict_treated(rows)[0]),
                    "predicted_purchase_propensity": float(model.predict_propensity(rows)[0]),
                    "synthetic": True,
                }
            raise ValueError("unknown uplift command")
    finally:
        await database.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m nudgeiq.uplift.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    simulate = commands.add_parser("simulate")
    simulate.add_argument("dataset_version_id")
    simulate.add_argument("--discount-percentage", type=float, default=0.10)
    simulate.add_argument("--attribution-window-hours", type=int, default=24)
    simulate.add_argument("--assignment-probability", type=float, default=0.5)
    simulate.add_argument("--seed", type=int, default=20260722)
    simulate.add_argument("--artifact-root", default="artifacts/uplift/datasets")
    validate = commands.add_parser("validate-dataset")
    validate.add_argument("uplift_dataset_version_id")
    for name in ("train-two-model", "train-transformed-outcome"):
        command = commands.add_parser(name)
        command.add_argument("uplift_dataset_version_id")
        command.add_argument("--artifact-root", default="artifacts/models/uplift")
    tune = commands.add_parser("tune")
    tune.add_argument("uplift_dataset_version_id")
    tune.add_argument("--artifact-root", default="artifacts/tuning/uplift")
    tune.add_argument("--model-artifact-root", default="artifacts/models/uplift")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("model_version_id")
    evaluate.add_argument("--split", default="validation")
    evaluate.add_argument("--output-root", default="artifacts/evaluations/uplift")
    compare = commands.add_parser("compare")
    compare.add_argument("model_version_id")
    policy = commands.add_parser("build-policy")
    policy.add_argument("model_version_id")
    policy.add_argument("--policy-type", default="profit")
    policy.add_argument("--maximum-target-fraction", type=float, default=0.5)
    policy.add_argument("--maximum-budget", type=float)
    policy.add_argument("--artifact-root", default="artifacts/uplift/policies")
    evaluate_policy_parser = commands.add_parser("evaluate-policy")
    evaluate_policy_parser.add_argument("policy_version_id")
    inspect = commands.add_parser("inspect-context")
    inspect.add_argument("model_version_id")
    inspect.add_argument("context_id")
    args = parser.parse_args()
    try:
        print(json.dumps(asyncio.run(_run(args)), indent=2, default=str, sort_keys=True))
    except Exception as error:
        print(f"uplift command failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()

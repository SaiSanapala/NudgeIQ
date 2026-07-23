"""Controlled pipeline, promotion, rollback, and shadow commands."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from nudgeiq.database.session import Database
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.pipelines.registry_reconciliation import reconcile_registry
from nudgeiq.pipelines.retraining import retraining_evaluation
from nudgeiq.pipelines.service import (
    approve_promotion,
    evaluate_model_promotion,
    evaluate_shadow,
    reject_promotion,
    rollback_promotion,
)
from nudgeiq.repositories.data import DataRepository
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.settings import get_settings


def _promotion_payload(item: Any) -> dict[str, Any]:
    return {
        "promotion_decision_id": item.promotion_decision_id,
        "candidate_model_version_id": item.candidate_model_version_id,
        "incumbent_model_version_id": item.incumbent_model_version_id,
        "model_type": item.model_type,
        "decision": item.decision,
        "decision_reason": item.decision_reason,
        "gates": item.gates,
        "approved_at": item.approved_at,
        "approved_by": item.approved_by,
    }


async def _run(args: argparse.Namespace) -> Any:
    settings = get_settings()
    database = Database(settings.database_url)
    try:
        async with database.session_factory() as session:
            operations, models = MonitoringRepository(session), RecommendationRepository(session)
            if args.command == "retraining-evaluation":
                configuration = json.loads(Path(args.config).read_text())
                run = await retraining_evaluation(
                    operations,
                    models,
                    DataRepository(session),
                    model_family=args.model_family,
                    source_dataset_version=args.dataset_version,
                    incumbent_model_version=args.incumbent_model,
                    configuration=configuration,
                    artifact_root=Path(args.artifact_root),
                    mlflow_tracking_uri=settings.mlflow_tracking_uri,
                )
                return {
                    "pipeline_run_id": run.pipeline_run_id,
                    "status": run.status,
                    "result": run.result,
                }
            if args.command == "evaluate-promotion":
                gate_config = json.loads(Path(args.gates).read_text())[args.model_type]
                candidate = json.loads(Path(args.candidate_metrics).read_text())
                incumbent = (
                    json.loads(Path(args.incumbent_metrics).read_text())
                    if args.incumbent_metrics
                    else {}
                )
                item = await evaluate_model_promotion(
                    operations,
                    models,
                    candidate_version=args.candidate_model,
                    incumbent_version=args.incumbent_model,
                    model_type=args.model_type,
                    candidate_metrics=candidate,
                    incumbent_metrics=incumbent,
                    gate_configuration=gate_config,
                    artifact_root=Path("artifacts/promotion-decisions"),
                    test_split_used=args.test_split_used,
                )
                return _promotion_payload(item)
            if args.command == "approve-promotion":
                return _promotion_payload(
                    await approve_promotion(
                        operations,
                        models,
                        args.decision_id,
                        approved_by=args.approved_by,
                        mlflow_tracking_uri=settings.mlflow_tracking_uri,
                    )
                )
            if args.command == "reject-promotion":
                return _promotion_payload(
                    await reject_promotion(
                        operations, args.decision_id, approved_by=args.approved_by
                    )
                )
            if args.command == "rollback":
                return _promotion_payload(
                    await rollback_promotion(
                        operations,
                        models,
                        args.decision_id,
                        approved_by=args.approved_by,
                        mlflow_tracking_uri=settings.mlflow_tracking_uri,
                    )
                )
            if args.command == "shadow":
                shadow_run = await evaluate_shadow(
                    operations,
                    request_id=args.request_id,
                    active_model_version=args.active_model,
                    shadow_model_version=args.shadow_model,
                    active_items=args.active_items.split(","),
                    shadow_items=args.shadow_items.split(","),
                )
                return {
                    "shadow_run_id": shadow_run.shadow_run_id,
                    "status": shadow_run.status,
                    "metrics": shadow_run.metrics,
                }
            if args.command == "cleanup-test-registry":
                return await reconcile_registry(
                    models,
                    tracking_uri=settings.mlflow_tracking_uri,
                    registered_model=args.registered_model,
                    cleanup_test_records=bool(args.confirmed_expired or args.namespace),
                    confirmed=bool(args.confirmed_expired or args.namespace),
                    namespace=args.namespace,
                )
            raise ValueError("unknown pipeline command")
    finally:
        await database.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m nudgeiq.pipelines.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate-promotion")
    evaluate.add_argument("candidate_model")
    evaluate.add_argument("incumbent_model", nargs="?")
    evaluate.add_argument(
        "--model-type", choices=("retrieval", "ranking", "uplift", "policy"), required=True
    )
    evaluate.add_argument("--candidate-metrics", required=True)
    evaluate.add_argument("--incumbent-metrics")
    evaluate.add_argument("--gates", default="configs/promotion-gates.json")
    evaluate.add_argument("--test-split-used", action="store_true")
    for name in ("approve-promotion", "reject-promotion", "rollback"):
        command = commands.add_parser(name)
        command.add_argument("decision_id")
        command.add_argument("--approved-by", required=True)
    shadow = commands.add_parser("shadow")
    shadow.add_argument("active_model")
    shadow.add_argument("shadow_model")
    shadow.add_argument("--request-id")
    shadow.add_argument("--active-items", required=True)
    shadow.add_argument("--shadow-items", required=True)
    retraining = commands.add_parser("retraining-evaluation")
    retraining.add_argument("model_family", choices=("retrieval", "ranking", "uplift"))
    retraining.add_argument("--config", default="configs/retraining-evaluation.json")
    retraining.add_argument("--dataset-version")
    retraining.add_argument("--incumbent-model")
    retraining.add_argument("--artifact-root", default="artifacts/pipelines")
    cleanup = commands.add_parser("cleanup-test-registry")
    cleanup.add_argument("--registered-model", default="nudgeiq-retrieval")
    cleanup.add_argument("--namespace")
    cleanup.add_argument("--confirmed-expired", action="store_true")
    cleanup.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(asyncio.run(_run(args)), indent=2, default=str))
    except Exception as error:
        print(f"pipeline command failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()

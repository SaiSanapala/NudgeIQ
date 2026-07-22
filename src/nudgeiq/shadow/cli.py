"""Shadow deployment lifecycle commands."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from nudgeiq.database.session import Database
from nudgeiq.models.operations import ShadowDeploymentStatus
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.settings import get_settings
from nudgeiq.shadow.schemas import ShadowDeploymentConfiguration
from nudgeiq.shadow.service import (
    ShadowRetentionPolicy,
    cleanup_shadow_artifacts,
    create_shadow_deployment,
    transition_shadow_deployment,
)


def _payload(item: Any) -> dict[str, Any]:
    return {
        "shadow_deployment_id": item.shadow_deployment_id,
        "model_family": item.model_family,
        "active_model_version": item.active_model_version_id,
        "shadow_model_version": item.shadow_model_version_id,
        "active_retrieval_configuration": item.active_retrieval_configuration_id,
        "shadow_retrieval_configuration": item.shadow_retrieval_configuration_id,
        "traffic_percentage": item.traffic_basis_points / 100,
        "status": item.status,
        "enabled": item.enabled,
    }


async def _run(args: argparse.Namespace) -> Any:
    database = Database(get_settings().database_url)
    try:
        async with database.session_factory() as session:
            operations = MonitoringRepository(session)
            if args.command == "cleanup":
                return await cleanup_shadow_artifacts(
                    operations,
                    Path(get_settings().shadow_artifact_root),
                    ShadowRetentionPolicy(
                        maximum_age_days=args.maximum_age_days,
                        failed_maximum_age_days=args.failed_maximum_age_days,
                        maximum_execution_count=args.maximum_execution_count,
                        maximum_total_bytes=args.maximum_total_bytes,
                    ),
                    dry_run=args.dry_run,
                )
            if args.command == "create":
                configuration = ShadowDeploymentConfiguration.model_validate_json(
                    Path(args.config).read_text()
                )
                return _payload(
                    await create_shadow_deployment(
                        operations, RecommendationRepository(session), configuration
                    )
                )
            if args.command == "inspect":
                item = await operations.get_shadow_deployment(args.deployment_id)
                if not item:
                    raise LookupError("shadow deployment not found")
                return _payload(item)
            target = {
                "activate": ShadowDeploymentStatus.ACTIVE,
                "pause": ShadowDeploymentStatus.PAUSED,
                "complete": ShadowDeploymentStatus.COMPLETED,
            }[args.command]
            return _payload(
                await transition_shadow_deployment(operations, args.deployment_id, target)
            )
    finally:
        await database.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m nudgeiq.shadow.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create")
    create.add_argument("--config", required=True)
    for name in ("activate", "pause", "complete", "inspect"):
        command = commands.add_parser(name)
        command.add_argument("deployment_id")
    cleanup = commands.add_parser("cleanup")
    cleanup.add_argument("--dry-run", action="store_true")
    cleanup.add_argument("--maximum-age-days", type=int, default=7)
    cleanup.add_argument("--failed-maximum-age-days", type=int, default=30)
    cleanup.add_argument("--maximum-execution-count", type=int, default=1000)
    cleanup.add_argument("--maximum-total-bytes", type=int, default=1_073_741_824)
    args = parser.parse_args()
    try:
        print(json.dumps(asyncio.run(_run(args)), indent=2, default=str))
    except Exception as error:
        print(f"shadow command failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()

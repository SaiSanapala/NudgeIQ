"""Monitoring lifecycle commands."""

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from nudgeiq.database.session import Database
from nudgeiq.models.operations import AlertStatus
from nudgeiq.monitoring.reference_profiles import (
    approve_reference_profile,
    archive_reference_profile,
    build_reference_profile,
    reject_reference_profile,
)
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.monitoring.schemas import MonitoringWindow
from nudgeiq.monitoring.service import load_monitoring_configuration, run_monitoring
from nudgeiq.monitoring.snapshots import cleanup_serving_evidence
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.settings import get_settings


async def _run(args: argparse.Namespace) -> Any:
    settings = get_settings()
    if args.command == "cleanup-serving-evidence":
        return await cleanup_serving_evidence(
            settings.database_url,
            before=datetime.now(UTC),
            dry_run=not args.apply,
        )
    database = Database(settings.database_url)
    try:
        async with database.session_factory() as session:
            repository = MonitoringRepository(session)
            models = RecommendationRepository(session)
            if args.command == "list-alerts":
                return [
                    {
                        "alert_id": item.alert_id,
                        "status": item.status,
                        "severity": item.severity,
                        "title": item.title,
                    }
                    for item in await repository.list_alerts()
                ]
            if args.command in {"acknowledge-alert", "resolve-alert"}:
                alert = await repository.get_alert(args.alert_id)
                if not alert:
                    raise LookupError("alert not found")
                now = datetime.now(UTC)
                if args.command == "acknowledge-alert":
                    if alert.status != AlertStatus.OPEN.value:
                        raise ValueError("only open alerts can be acknowledged")
                    alert.status, alert.acknowledged_at = AlertStatus.ACKNOWLEDGED.value, now
                else:
                    if alert.status not in {AlertStatus.OPEN.value, AlertStatus.ACKNOWLEDGED.value}:
                        raise ValueError("only open or acknowledged alerts can be resolved")
                    alert.status, alert.resolved_at = AlertStatus.RESOLVED.value, now
                await repository.commit()
                return {"alert_id": alert.alert_id, "status": alert.status}
            if args.command in {"suppress-alert", "unsuppress-alert"}:
                alert = await repository.get_alert(args.alert_id)
                if not alert:
                    raise LookupError("alert not found")
                now = datetime.now(UTC)
                if args.command == "suppress-alert":
                    if alert.status not in {AlertStatus.OPEN.value, AlertStatus.ACKNOWLEDGED.value}:
                        raise ValueError("only open or acknowledged alerts can be suppressed")
                    alert.metadata_ = {**alert.metadata_, "pre_suppression_status": alert.status}
                    alert.status = AlertStatus.SUPPRESSED.value
                    alert.suppressed_at, alert.suppressed_by = now, args.suppressed_by
                    alert.suppression_reason = args.reason
                    alert.suppression_expires_at = (
                        now + timedelta(seconds=args.expires_in_seconds)
                        if args.expires_in_seconds
                        else None
                    )
                else:
                    if alert.status != AlertStatus.SUPPRESSED.value:
                        raise ValueError("only suppressed alerts can be unsuppressed")
                    alert.status = str(
                        alert.metadata_.get("pre_suppression_status", AlertStatus.OPEN.value)
                    )
                await repository.commit()
                return {"alert_id": alert.alert_id, "status": alert.status}
            if args.command in {"build-reference", "propose-reference-rotation"}:
                record = await build_reference_profile(
                    repository,
                    models,
                    model_version_id=args.model_version,
                    artifact_root=Path(settings.monitoring_artifact_root) / "drift-reference",
                    source_split=args.source_split,
                )
                return {
                    "reference_profile_id": record.reference_profile_id,
                    "status": record.status,
                    "artifact_path": record.artifact_path,
                    "sample_size": record.sample_size,
                }
            if args.command == "approve-reference":
                record = await approve_reference_profile(
                    repository, args.reference_profile_id, approved_by=args.approved_by
                )
                return {
                    "reference_profile_id": record.reference_profile_id,
                    "status": record.status,
                }
            if args.command == "archive-reference":
                record = await archive_reference_profile(repository, args.reference_profile_id)
                return {
                    "reference_profile_id": record.reference_profile_id,
                    "status": record.status,
                }
            if args.command == "reject-reference":
                record = await reject_reference_profile(
                    repository,
                    args.reference_profile_id,
                    rejected_by=args.rejected_by,
                    reason=args.reason,
                )
                return {
                    "reference_profile_id": record.reference_profile_id,
                    "status": record.status,
                    "rejection_reason": record.rejection_reason,
                }
            command_config = Path(f"configs/monitoring-{args.command}.json")
            config = load_monitoring_configuration(
                Path(
                    args.config
                    or (
                        command_config
                        if command_config.is_file()
                        else settings.monitoring_config_path
                    )
                )
            )
            if args.command == "feature-drift" and args.reference and args.current:
                config = {
                    **config,
                    "reference_features": json.loads(Path(args.reference).read_text()),
                    "current_features": json.loads(Path(args.current).read_text()),
                }
            window = MonitoringWindow.trailing(args.window)
            command_type = {
                "data-quality": "data_quality",
                "feature-drift": "feature_drift",
                "delayed-quality": "delayed_quality",
                "retrieval-sources": "retrieval_sources",
                "popularity-bands": "popularity_bands",
                "experiment-integrity": "experiment_integrity",
                "replay-integrity": "replay_integrity",
            }.get(args.command, args.command)
            subject = {
                "model_version_id": getattr(args, "model_version", None),
                "policy_version_id": getattr(args, "policy_version", None),
                "experiment_id": getattr(args, "experiment_id", None),
                "replay_run_id": getattr(args, "replay_run_id", None),
            }
            monitoring_types = (
                ("system", "data_quality", "recommendations")
                if args.command == "run-all"
                else (command_type,)
            )
            results = []
            for monitoring_type in monitoring_types:
                run = await run_monitoring(
                    repository,
                    monitoring_type=monitoring_type,
                    window=window,
                    configuration=config,
                    artifact_root=Path(settings.monitoring_artifact_root),
                    subject=subject,
                )
                results.append(
                    {
                        "monitoring_run_id": run.monitoring_run_id,
                        "monitoring_type": monitoring_type,
                        "status": run.status,
                        "summary": run.summary,
                        "artifact_path": run.artifact_path,
                    }
                )
            return {"runs": results} if args.command == "run-all" else results[0]
    finally:
        await database.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m nudgeiq.monitoring.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in (
        "system",
        "data-quality",
        "recommendations",
        "delayed-quality",
        "retrieval-sources",
        "popularity-bands",
        "run-all",
    ):
        command = commands.add_parser(name)
        command.add_argument("--window", default="24h")
        command.add_argument("--config")
    for name, target in (
        ("feature-drift", "model_version"),
        ("uplift", "policy_version"),
        ("experiment-integrity", "experiment_id"),
        ("policy", "policy_version"),
        ("replay-integrity", "replay_run_id"),
        ("experiment", "experiment_id"),
        ("replay", "replay_run_id"),
    ):
        command = commands.add_parser(name)
        command.add_argument(target)
        command.add_argument("--window", default="7d")
        command.add_argument("--config")
        if name == "feature-drift":
            command.add_argument("--reference")
            command.add_argument("--current")
    for name in ("build-reference", "propose-reference-rotation"):
        command = commands.add_parser(name)
        command.add_argument("model_version")
        command.add_argument("--source-split", choices=("train", "validation"), default="train")
    approve = commands.add_parser("approve-reference")
    approve.add_argument("reference_profile_id")
    approve.add_argument("--approved-by", required=True)
    archive = commands.add_parser("archive-reference")
    archive.add_argument("reference_profile_id")
    reject = commands.add_parser("reject-reference")
    reject.add_argument("reference_profile_id")
    reject.add_argument("--rejected-by", required=True)
    reject.add_argument("--reason", required=True)
    commands.add_parser("list-alerts")
    for name in ("acknowledge-alert", "resolve-alert"):
        command = commands.add_parser(name)
        command.add_argument("alert_id")
    suppress = commands.add_parser("suppress-alert")
    suppress.add_argument("alert_id")
    suppress.add_argument("--suppressed-by", required=True)
    suppress.add_argument("--reason", required=True)
    suppress.add_argument("--expires-in-seconds", type=int)
    unsuppress = commands.add_parser("unsuppress-alert")
    unsuppress.add_argument("alert_id")
    cleanup = commands.add_parser("cleanup-serving-evidence")
    cleanup.add_argument(
        "--apply",
        action="store_true",
        help="delete expired detailed evidence; the default is a dry run",
    )
    args = parser.parse_args()
    try:
        print(json.dumps(asyncio.run(_run(args)), indent=2, default=str))
    except Exception as error:
        print(f"monitoring command failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()

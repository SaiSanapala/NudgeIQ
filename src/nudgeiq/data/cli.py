"""CLI for reproducible data acquisition, validation, ingestion, and splitting."""

import argparse
import asyncio
import csv
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select

from nudgeiq.data.fixtures import synthetic_retailrocket_rows
from nudgeiq.data.pipeline import (
    dataset_version_id,
    file_checksum,
    manifest_checksum,
    process_interaction_rows,
    rejection_jsonl,
)
from nudgeiq.data.sources import RETAILROCKET_NAME, RETAILROCKET_SOURCE, download_retailrocket
from nudgeiq.data.splitting import global_temporal_split
from nudgeiq.database.session import Database
from nudgeiq.models.data import Interaction
from nudgeiq.repositories.data import DataRepository
from nudgeiq.settings import get_settings


def _rows(args: argparse.Namespace) -> list[dict[str, str]]:
    if args.fixture:
        return synthetic_retailrocket_rows()
    if args.input is None:
        raise ValueError("--input is required unless --fixture is selected")
    with Path(args.input).open(newline="", encoding="utf-8") as source_file:
        return list(csv.DictReader(source_file))


def _processed(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    return process_interaction_rows(_rows(args))


def _raw_checksum(args: argparse.Namespace) -> str:
    return "synthetic-fixture-v1" if args.fixture else file_checksum(args.input)


async def _ingest(args: argparse.Namespace) -> None:
    started_at = datetime.now(UTC)
    started = time.perf_counter()
    configuration = {"source_format": "retailrocket_events_csv", "synthetic_fixture": args.fixture}
    run_id = str(uuid.uuid4())
    database = Database(get_settings().database_url)
    try:
        try:
            processed = _processed(args)
            raw_checksum = _raw_checksum(args)
        except Exception as exc:
            async with database.session_factory.begin() as session:
                await DataRepository(session).record_failed_run(
                    run_id, RETAILROCKET_SOURCE, started_at, configuration, str(exc)
                )
            raise
        version = dataset_version_id(
            RETAILROCKET_NAME, RETAILROCKET_SOURCE, raw_checksum, configuration
        )
        async with database.session_factory.begin() as session:
            await DataRepository(session).persist_processed_dataset(
                processed,
                version,
                RETAILROCKET_NAME,
                RETAILROCKET_SOURCE,
                raw_checksum,
                manifest_checksum(processed, configuration),
                configuration,
                run_id,
                started_at,
                int((time.perf_counter() - started) * 1000),
            )
        if processed.rejections:
            report = Path("data/rejections") / f"{version}.jsonl"
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(
                rejection_jsonl(processed.rejections, version) + "\n", encoding="utf-8"
            )
        print(
            f"ingested dataset_version_id={version} accepted={len(processed.interactions)} "
            f"rejected={len(processed.rejections)} duplicates={processed.duplicate_count}"
        )
    finally:
        await database.dispose()


async def _split(args: argparse.Namespace) -> None:
    database = Database(get_settings().database_url)
    try:
        async with database.session_factory.begin() as session:
            events = list(
                (
                    await session.scalars(
                        select(Interaction).where(
                            Interaction.dataset_version_id == args.dataset_version_id
                        )
                    )
                ).all()
            )
            from nudgeiq.data.schemas import CanonicalInteraction

            canonical = [
                CanonicalInteraction(
                    event_id=e.event_id,
                    user_id=e.user_id,
                    item_id=e.item_id,
                    event_type=e.event_type,
                    event_timestamp=e.event_timestamp,
                    session_id=e.session_id,
                    source=e.source,
                    recommendation_request_id=e.recommendation_request_id,
                    experiment_id=e.experiment_id,
                    variant=e.variant,
                    promotion_id=e.promotion_id,
                    metadata=e.metadata_json,
                    ingested_at=e.ingested_at,
                )
                for e in events
            ]
            split = global_temporal_split(canonical)
            await DataRepository(session).persist_splits(args.dataset_version_id, split)
        print(
            f"split dataset_version_id={args.dataset_version_id} "
            f"counts={split.counts} boundaries={split.boundaries}"
        )
    finally:
        await database.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m nudgeiq.data.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download")
    download.add_argument("--destination", default="data/raw/retailrocket")
    for name in ("validate", "summarize", "ingest"):
        command = commands.add_parser(name)
        command.add_argument("--input")
        command.add_argument("--fixture", action="store_true")
    split = commands.add_parser("split")
    split.add_argument("dataset_version_id")
    args = parser.parse_args()
    try:
        if args.command == "download":
            print(f"downloaded to {download_retailrocket(Path(args.destination))}")
        elif args.command in {"validate", "summarize"}:
            processed = _processed(args)
            print(
                processed.summary
                | {
                    "rows_read": processed.rows_read,
                    "rejected": len(processed.rejections),
                    "duplicates": processed.duplicate_count,
                }
            )
        elif args.command == "ingest":
            asyncio.run(_ingest(args))
        else:
            asyncio.run(_split(args))
    except Exception as exc:
        print(f"data command failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()

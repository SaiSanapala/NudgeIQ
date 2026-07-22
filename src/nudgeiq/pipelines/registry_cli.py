"""Report-first registry reconciliation command."""

import argparse
import asyncio
import json
import sys

from nudgeiq.database.session import Database
from nudgeiq.pipelines.registry_reconciliation import reconcile_registry
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.settings import get_settings


async def _run(args: argparse.Namespace) -> dict[str, object]:
    settings = get_settings()
    database = Database(settings.database_url)
    try:
        async with database.session_factory() as session:
            return await reconcile_registry(
                RecommendationRepository(session),
                tracking_uri=settings.mlflow_tracking_uri,
                registered_model=args.registered_model,
                cleanup_test_records=args.cleanup_test_records,
                confirmed=args.confirm,
            )
    finally:
        await database.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m nudgeiq.pipelines.registry_cli")
    parser.add_argument("--registered-model", default="nudgeiq-retrieval")
    parser.add_argument("--cleanup-test-records", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(asyncio.run(_run(args)), indent=2, default=str))
    except Exception as error:
        print(f"registry reconciliation failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()

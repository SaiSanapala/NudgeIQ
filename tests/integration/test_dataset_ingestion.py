"""PostgreSQL integration coverage for fixture ingestion and persisted temporal splits."""

import subprocess
import uuid

import pytest
from sqlalchemy import func, select

from nudgeiq.data.fixtures import synthetic_retailrocket_rows
from nudgeiq.data.pipeline import dataset_version_id, manifest_checksum, process_interaction_rows
from nudgeiq.data.splitting import global_temporal_split
from nudgeiq.database.session import Database
from nudgeiq.models.data import DatasetVersion, Interaction
from nudgeiq.repositories.data import DataRepository
from nudgeiq.settings import Settings


@pytest.mark.integration
async def test_fixture_ingestion_is_idempotent_and_persists_splits(
    service_settings: Settings,
) -> None:
    migration = subprocess.run(
        ["alembic", "upgrade", "head"], check=False, capture_output=True, text=True
    )
    assert migration.returncode == 0, migration.stderr
    processed = process_interaction_rows(synthetic_retailrocket_rows())
    configuration = {"source_format": "retailrocket_events_csv", "synthetic_fixture": True}
    version = dataset_version_id("retailrocket", "synthetic", "synthetic-fixture-v1", configuration)
    database = Database(service_settings.database_url)
    try:
        async with database.session_factory.begin() as session:
            repository = DataRepository(session)
            await repository.persist_processed_dataset(
                processed,
                version,
                "retailrocket",
                "synthetic",
                "synthetic-fixture-v1",
                manifest_checksum(processed, configuration),
                configuration,
                str(uuid.uuid4()),
                started_at=processed.interactions[0].ingested_at,
                runtime_ms=1,
            )
            await repository.persist_processed_dataset(
                processed,
                version,
                "retailrocket",
                "synthetic",
                "synthetic-fixture-v1",
                manifest_checksum(processed, configuration),
                configuration,
                str(uuid.uuid4()),
                started_at=processed.interactions[0].ingested_at,
                runtime_ms=1,
            )
            await repository.persist_splits(version, global_temporal_split(processed.interactions))
        async with database.session_factory() as session:
            assert await session.get(DatasetVersion, version) is not None
            interaction_count = await session.scalar(
                select(func.count())
                .select_from(Interaction)
                .where(Interaction.dataset_version_id == version)
            )
            assert interaction_count == len(processed.interactions)
            assert (
                await DataRepository(session).split_summary(version)
                == global_temporal_split(processed.interactions).counts
            )
    finally:
        await database.dispose()

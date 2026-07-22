"""Batch persistence and metadata reads for the data pipeline."""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from nudgeiq.data.pipeline import ProcessedDataset
from nudgeiq.data.splitting import SplitResult
from nudgeiq.models.data import (
    DataQualityResult,
    DatasetVersion,
    IngestionRun,
    IngestionStatus,
    Interaction,
    Item,
    SplitAssignment,
    User,
)


class DataRepository:
    """Persist data in batches using PostgreSQL conflict handling for idempotency."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def persist_processed_dataset(
        self,
        processed: ProcessedDataset,
        dataset_version_id: str,
        dataset_name: str,
        source: str,
        raw_checksum: str,
        manifest_checksum: str,
        configuration: dict[str, Any],
        run_id: str,
        started_at: datetime,
        runtime_ms: int,
    ) -> None:
        summary = processed.summary
        event_ids = [event.event_id for event in processed.interactions]
        existing_events = (
            await self.session.execute(
                select(Interaction.event_id, Interaction.dataset_version_id).where(
                    Interaction.event_id.in_(event_ids)
                )
            )
        ).all()
        conflicting_versions = sorted(
            {
                existing_version
                for _, existing_version in existing_events
                if existing_version != dataset_version_id
            }
        )
        if conflicting_versions:
            raise ValueError(
                "raw events already belong to a different dataset version: "
                f"{', '.join(conflicting_versions)}"
            )
        await self.session.execute(
            insert(DatasetVersion)
            .values(
                dataset_version_id=dataset_version_id,
                dataset_name=dataset_name,
                source=source,
                raw_checksum=raw_checksum,
                manifest_checksum=manifest_checksum,
                minimum_event_timestamp=datetime.fromisoformat(summary["minimum_event_timestamp"]),
                maximum_event_timestamp=datetime.fromisoformat(summary["maximum_event_timestamp"]),
                user_count=summary["user_count"],
                item_count=summary["item_count"],
                interaction_count=summary["interaction_count"],
                event_type_counts=summary["event_type_counts"],
                configuration=configuration,
                schema_version="v1",
            )
            .on_conflict_do_nothing(index_elements=[DatasetVersion.dataset_version_id])
        )
        await self.session.execute(
            insert(User)
            .values(
                [
                    {
                        "user_id": user.user_id,
                        "created_at": user.created_at,
                        "first_seen_at": user.first_seen_at,
                        "last_seen_at": user.last_seen_at,
                        "total_interactions": user.total_interactions,
                        "metadata_json": user.metadata,
                    }
                    for user in processed.users
                ]
            )
            .on_conflict_do_nothing(index_elements=[User.user_id])
        )
        await self.session.execute(
            insert(Item)
            .values(
                [
                    {
                        "item_id": item.item_id,
                        "name": item.name,
                        "category_id": item.category_id,
                        "brand": item.brand,
                        "price": item.price,
                        "active": item.active,
                        "created_at": item.created_at,
                        "metadata_json": item.metadata,
                    }
                    for item in processed.items
                ]
            )
            .on_conflict_do_nothing(index_elements=[Item.item_id])
        )
        event_rows = [
            {
                "event_id": event.event_id,
                "dataset_version_id": dataset_version_id,
                "user_id": event.user_id,
                "item_id": event.item_id,
                "event_type": event.event_type,
                "event_timestamp": event.event_timestamp,
                "session_id": event.session_id,
                "source": event.source,
                "recommendation_request_id": event.recommendation_request_id,
                "experiment_id": event.experiment_id,
                "variant": event.variant,
                "promotion_id": event.promotion_id,
                "metadata_json": event.metadata,
                "ingested_at": event.ingested_at,
            }
            for event in processed.interactions
        ]
        await self.session.execute(
            insert(Interaction)
            .values(event_rows)
            .on_conflict_do_nothing(index_elements=[Interaction.event_id])
        )
        status = (
            IngestionStatus.COMPLETED_WITH_REJECTIONS
            if processed.rejections
            else IngestionStatus.COMPLETED
        )
        await self.session.execute(
            insert(IngestionRun)
            .values(
                ingestion_run_id=run_id,
                dataset_version_id=dataset_version_id,
                source=source,
                status=status,
                started_at=started_at,
                completed_at=datetime.now(UTC),
                rows_read=processed.rows_read,
                rows_accepted=len(processed.interactions),
                rows_rejected=len(processed.rejections),
                duplicate_count=processed.duplicate_count,
                runtime_ms=runtime_ms,
                configuration=configuration,
            )
            .on_conflict_do_update(
                index_elements=[IngestionRun.ingestion_run_id], set_={"status": status}
            )
        )
        await self.session.execute(
            insert(DataQualityResult).values(
                dataset_version_id=dataset_version_id,
                check_name="rejected_rows",
                passed=not processed.rejections,
                affected_row_count=len(processed.rejections),
                details={"duplicate_count": processed.duplicate_count},
            )
        )

    async def persist_splits(self, dataset_version_id: str, split: SplitResult) -> None:
        rows = [
            {
                "event_id": event_id,
                "dataset_version_id": dataset_version_id,
                "split_name": split_name,
                "split_configuration": split.configuration,
            }
            for event_id, split_name in split.assignments.items()
        ]
        await self.session.execute(
            insert(SplitAssignment)
            .values(rows)
            .on_conflict_do_nothing(
                index_elements=[SplitAssignment.event_id, SplitAssignment.dataset_version_id]
            )
        )

    async def record_failed_run(
        self,
        run_id: str,
        source: str,
        started_at: datetime,
        configuration: dict[str, Any],
        error: str,
    ) -> None:
        """Record a failed run when normalization prevents dataset persistence."""
        await self.session.execute(
            insert(IngestionRun).values(
                ingestion_run_id=run_id,
                source=source,
                status=IngestionStatus.FAILED,
                started_at=started_at,
                completed_at=datetime.now(UTC),
                error_message=error,
                rows_read=0,
                rows_accepted=0,
                rows_rejected=0,
                duplicate_count=0,
                configuration=configuration,
            )
        )

    async def list_datasets(self) -> list[DatasetVersion]:
        return list(
            (
                await self.session.scalars(
                    select(DatasetVersion).order_by(DatasetVersion.created_at.desc())
                )
            ).all()
        )

    async def get_dataset(self, dataset_version_id: str) -> DatasetVersion | None:
        return await self.session.get(DatasetVersion, dataset_version_id)

    async def list_runs(self) -> list[IngestionRun]:
        return list(
            (
                await self.session.scalars(
                    select(IngestionRun).order_by(IngestionRun.started_at.desc())
                )
            ).all()
        )

    async def quality(self, dataset_version_id: str) -> list[DataQualityResult]:
        return list(
            (
                await self.session.scalars(
                    select(DataQualityResult).where(
                        DataQualityResult.dataset_version_id == dataset_version_id
                    )
                )
            ).all()
        )

    async def split_summary(self, dataset_version_id: str) -> dict[str, int]:
        rows = await self.session.execute(
            select(SplitAssignment.split_name, func.count())
            .where(SplitAssignment.dataset_version_id == dataset_version_id)
            .group_by(SplitAssignment.split_name)
        )
        return {name.value: count for name, count in rows}

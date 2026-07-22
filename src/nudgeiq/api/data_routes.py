"""Read-only administrative metadata endpoints for ingested datasets."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from nudgeiq.database.session import get_db_session
from nudgeiq.repositories.data import DataRepository

router = APIRouter(prefix="/data", tags=["data"])


def _dataset_response(dataset: Any) -> dict[str, Any]:
    return {
        "dataset_version_id": dataset.dataset_version_id,
        "dataset_name": dataset.dataset_name,
        "source": dataset.source,
        "source_version": dataset.source_version,
        "raw_checksum": dataset.raw_checksum,
        "manifest_checksum": dataset.manifest_checksum,
        "minimum_event_timestamp": dataset.minimum_event_timestamp,
        "maximum_event_timestamp": dataset.maximum_event_timestamp,
        "user_count": dataset.user_count,
        "item_count": dataset.item_count,
        "interaction_count": dataset.interaction_count,
        "event_type_counts": dataset.event_type_counts,
        "configuration": dataset.configuration,
        "schema_version": dataset.schema_version,
        "created_at": dataset.created_at,
    }


@router.get("/datasets")
async def list_datasets(session: AsyncSession = Depends(get_db_session)) -> list[dict[str, Any]]:
    return [_dataset_response(dataset) for dataset in await DataRepository(session).list_datasets()]


@router.get("/datasets/{dataset_version_id}")
async def get_dataset(
    dataset_version_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    dataset = await DataRepository(session).get_dataset(dataset_version_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset version not found")
    return _dataset_response(dataset)


@router.get("/ingestion-runs")
async def list_ingestion_runs(
    session: AsyncSession = Depends(get_db_session),
) -> list[dict[str, Any]]:
    runs = await DataRepository(session).list_runs()
    return [
        {
            "ingestion_run_id": run.ingestion_run_id,
            "dataset_version_id": run.dataset_version_id,
            "source": run.source,
            "status": run.status,
            "started_at": run.started_at,
            "completed_at": run.completed_at,
            "rows_read": run.rows_read,
            "rows_accepted": run.rows_accepted,
            "rows_rejected": run.rows_rejected,
            "duplicate_count": run.duplicate_count,
            "runtime_ms": run.runtime_ms,
        }
        for run in runs
    ]


@router.get("/quality/{dataset_version_id}")
async def get_quality(
    dataset_version_id: str, session: AsyncSession = Depends(get_db_session)
) -> list[dict[str, Any]]:
    return [
        {
            "check_name": result.check_name,
            "passed": result.passed,
            "affected_row_count": result.affected_row_count,
            "details": result.details,
            "created_at": result.created_at,
        }
        for result in await DataRepository(session).quality(dataset_version_id)
    ]


@router.get("/splits/{dataset_version_id}/summary")
async def split_summary(
    dataset_version_id: str, session: AsyncSession = Depends(get_db_session)
) -> dict[str, Any]:
    return {
        "dataset_version_id": dataset_version_id,
        "counts": await DataRepository(session).split_summary(dataset_version_id),
    }

"""Best-effort, bounded pre-decision serving feature snapshots."""

import logging
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import Any

from sqlalchemy import delete
from sqlalchemy.exc import IntegrityError

from nudgeiq.database.session import Database
from nudgeiq.models.operations import FeatureSnapshot
from nudgeiq.monitoring.repositories import MonitoringRepository

logger = logging.getLogger(__name__)


async def persist_feature_snapshot(
    database_url: str,
    *,
    request_id: str,
    model_version_id: str | None,
    feature_set_version: str,
    features: dict[str, Any],
    source: str = "live",
    retention_days: int = 30,
) -> None:
    """Persist only scalar pre-decision values; failure is deliberately non-serving-critical."""
    if not model_version_id:
        return
    safe = {
        str(name): value
        for name, value in features.items()
        if value is None or isinstance(value, (bool, int, float, str))
    }
    now = datetime.now(UTC)
    identifier = (
        "feature-snapshot-" + sha256(f"{request_id}:{model_version_id}".encode()).hexdigest()[:20]
    )
    database = Database(database_url)
    try:
        async with database.session_factory() as session:
            repository = MonitoringRepository(session)
            await repository.add_feature_snapshot(
                FeatureSnapshot(
                    feature_snapshot_id=identifier,
                    recommendation_request_id=request_id,
                    model_version_id=model_version_id,
                    feature_set_version=feature_set_version,
                    source=source,
                    feature_order=sorted(safe),
                    features=safe,
                    captured_at=now,
                    expires_at=now + timedelta(days=retention_days),
                )
            )
            await session.execute(delete(FeatureSnapshot).where(FeatureSnapshot.expires_at < now))
            await repository.commit()
    except IntegrityError:
        logger.debug("feature snapshot already exists", extra={"request_id": request_id})
    except Exception:
        logger.exception("feature snapshot persistence failed", extra={"request_id": request_id})
    finally:
        await database.dispose()

"""Best-effort, bounded, exact pre-decision serving evidence."""

import json
import logging
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert

from nudgeiq.database.session import Database
from nudgeiq.models.operations import FeatureSnapshot, RecommendationCandidate
from nudgeiq.monitoring.prometheus import record_operation
from nudgeiq.uplift.schemas import HIDDEN_COLUMNS, POST_TREATMENT_COLUMNS

logger = logging.getLogger(__name__)


def _checksum(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    return sha256(encoded).hexdigest()


def exact_feature_snapshot(
    *,
    request_id: str,
    model_version_id: str,
    entity_id: str,
    feature_set_version: str,
    feature_registry_version: str,
    feature_order: tuple[str, ...],
    features: dict[str, Any],
    prediction_timestamp: datetime,
    source: str,
    schema_version: str = "feature-snapshot-v2",
) -> dict[str, Any]:
    """Validate and serialize the exact ordered values consumed by a model."""
    prohibited = (HIDDEN_COLUMNS | POST_TREATMENT_COLUMNS).intersection(feature_order)
    if prohibited:
        raise ValueError(f"prohibited feature snapshot fields: {sorted(prohibited)}")
    if tuple(features) != feature_order:
        raise ValueError("feature snapshot order does not match model feature order")
    safe: dict[str, Any] = {}
    for name in feature_order:
        value = features[name]
        if value is not None and not isinstance(value, (bool, int, float, str)):
            raise TypeError(f"feature {name} is not a supported scalar")
        safe[name] = value
    payload: dict[str, Any] = {
        "recommendation_request_id": request_id,
        "model_version_id": model_version_id,
        "entity_id": entity_id,
        "feature_set_version": feature_set_version,
        "feature_registry_version": feature_registry_version,
        "feature_order": list(feature_order),
        "features": safe,
        "feature_types": {
            name: ("null" if value is None else type(value).__name__)
            for name, value in safe.items()
        },
        "missing_indicators": {name: value is None for name, value in safe.items()},
        "default_indicators": {name: False for name in feature_order},
        "prediction_timestamp": prediction_timestamp,
        "source": source,
        "schema_version": schema_version,
    }
    payload["snapshot_checksum"] = _checksum(payload)
    return payload


async def persist_serving_evidence(
    database_url: str,
    *,
    snapshots: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    feature_retention_days: int = 30,
    candidate_retention_days: int = 30,
) -> None:
    """Persist exact inputs and candidates without making serving depend on telemetry."""
    now = datetime.now(UTC)
    database = Database(database_url)
    try:
        async with database.session_factory() as session:
            if snapshots:
                rows = []
                for payload in snapshots:
                    identifier = (
                        "feature-snapshot-"
                        + sha256(
                            (
                                f"{payload['recommendation_request_id']}:"
                                f"{payload['model_version_id']}:{payload['entity_id']}"
                            ).encode()
                        ).hexdigest()[:20]
                    )
                    rows.append(
                        {
                            "feature_snapshot_id": identifier,
                            **payload,
                            "captured_at": now,
                            "expires_at": now + timedelta(days=feature_retention_days),
                        }
                    )
                await session.execute(
                    insert(FeatureSnapshot)
                    .values(rows)
                    .on_conflict_do_nothing(constraint="uq_feature_snapshot_request_model_entity")
                )
            if candidates:
                candidate_rows = []
                for payload in candidates:
                    identifier = (
                        "candidate-"
                        + sha256(
                            (
                                f"{payload['recommendation_request_id']}:{payload['item_id']}"
                            ).encode()
                        ).hexdigest()[:24]
                    )
                    candidate_rows.append(
                        {
                            "recommendation_candidate_id": identifier,
                            **payload,
                            "expires_at": now + timedelta(days=candidate_retention_days),
                        }
                    )
                await session.execute(
                    insert(RecommendationCandidate)
                    .values(candidate_rows)
                    .on_conflict_do_nothing(constraint="uq_recommendation_candidate_request_item")
                )
            await session.execute(delete(FeatureSnapshot).where(FeatureSnapshot.expires_at < now))
            await session.execute(
                delete(RecommendationCandidate).where(RecommendationCandidate.expires_at < now)
            )
            await session.commit()
        record_operation("feature_snapshot_write", "completed")
        record_operation("candidate_evidence_write", "completed")
    except Exception:
        record_operation("feature_snapshot_write", "failed")
        record_operation("candidate_evidence_write", "failed")
        logger.exception("serving evidence persistence failed")
    finally:
        await database.dispose()


async def cleanup_serving_evidence(
    database_url: str, *, before: datetime, dry_run: bool = True
) -> dict[str, int]:
    """Remove only expired detailed evidence; request and aggregate rows remain."""
    database = Database(database_url)
    try:
        async with database.session_factory() as session:
            snapshots = int(
                await session.scalar(
                    select(func.count())
                    .select_from(FeatureSnapshot)
                    .where(FeatureSnapshot.expires_at < before)
                )
                or 0
            )
            candidates = int(
                await session.scalar(
                    select(func.count())
                    .select_from(RecommendationCandidate)
                    .where(RecommendationCandidate.expires_at < before)
                )
                or 0
            )
            if not dry_run:
                await session.execute(
                    delete(FeatureSnapshot).where(FeatureSnapshot.expires_at < before)
                )
                await session.execute(
                    delete(RecommendationCandidate).where(
                        RecommendationCandidate.expires_at < before
                    )
                )
                await session.commit()
            return {"feature_snapshots": snapshots, "recommendation_candidates": candidates}
    finally:
        await database.dispose()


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
    """Compatibility wrapper; unsupported generic snapshots are intentionally not persisted."""
    if model_version_id:
        logger.warning(
            "generic feature snapshot rejected; exact model feature order is required",
            extra={"request_id": request_id, "model_version_id": model_version_id},
        )
        record_operation("feature_snapshot_write", "unsupported")

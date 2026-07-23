"""Checksummed feature references and approval-controlled rotation."""

import json
import os
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from nudgeiq.models.operations import DriftReferenceProfile, ReferenceProfileStatus
from nudgeiq.models.recommendation import TrainingStatus
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.ranking.artifacts import load_ranking_dataset
from nudgeiq.recommendation.artifacts import ArtifactError, sha256_file
from nudgeiq.repositories.recommendation import RecommendationRepository


def feature_profile(values: list[Any], *, bins: int = 10) -> dict[str, Any]:
    present = [value for value in values if value is not None]
    missing = len(values) - len(present)
    numeric = bool(present) and all(
        isinstance(value, (int, float)) and not isinstance(value, bool) for value in present
    )
    if numeric:
        array = np.asarray(present, dtype=float)
        finite = array[np.isfinite(array)]
        if not len(finite):
            return {
                "type": "numeric",
                "count": len(values),
                "missing_count": missing,
                "finite_count": 0,
                "values": [],
            }
        counts, edges = np.histogram(finite, bins=min(bins, max(1, len(set(finite)))))
        return {
            "type": "numeric",
            "count": len(values),
            "missing_count": missing,
            "finite_count": len(finite),
            "mean": float(np.mean(finite)),
            "standard_deviation": float(np.std(finite)),
            "minimum": float(np.min(finite)),
            "maximum": float(np.max(finite)),
            "quantiles": {str(q): float(np.quantile(finite, q)) for q in (0, 0.25, 0.5, 0.75, 1)},
            "histogram_bin_boundaries": edges.tolist(),
            "histogram_counts": counts.tolist(),
            "values": finite.tolist(),
        }
    categories = Counter(str(value) for value in present)
    rare = sorted(name for name, count in categories.items() if count < 2)
    return {
        "type": "categorical",
        "count": len(values),
        "missing_count": missing,
        "known_values": sorted(categories),
        "category_frequencies": dict(sorted(categories.items())),
        "rare_category_policy": {"minimum_count": 2, "group": "__rare__"},
        "rare_categories": rare,
        "values": [str(value) for value in present],
    }


def build_feature_profiles(rows: list[Any], feature_order: tuple[str, ...]) -> dict[str, Any]:
    return {
        name: feature_profile([row.features.get(name) for row in rows]) for name in feature_order
    }


def _profile_id(
    model_version_id: str,
    feature_set_version: str,
    source_split: str,
    configuration: dict[str, Any],
) -> str:
    payload = json.dumps(
        [model_version_id, feature_set_version, source_split, configuration],
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"drift-reference-{sha256(payload.encode()).hexdigest()[:20]}"


async def build_reference_profile(
    operations: MonitoringRepository,
    models: RecommendationRepository,
    *,
    model_version_id: str,
    artifact_root: Path,
    source_split: str = "train",
    extraction_configuration: dict[str, Any] | None = None,
) -> DriftReferenceProfile:
    if source_split not in {"train", "validation"}:
        raise ValueError("reference source split must be train or validation; TEST is prohibited")
    model = await models.get_model(model_version_id)
    if not model or model.training_status is not TrainingStatus.COMPLETED:
        raise ValueError("completed model version is required")
    ranking_version = model.configuration.get("ranking_dataset_version_id")
    if not ranking_version:
        raise ValueError("automatic reference extraction currently supports ranking models")
    dataset_record = await models.get_ranking_dataset(str(ranking_version))
    if not dataset_record or not dataset_record.artifact_path:
        raise ValueError("ranking dataset artifact is unavailable")
    dataset, manifest = load_ranking_dataset(Path(dataset_record.artifact_path))
    if manifest["manifest_checksum"] != dataset_record.artifact_checksum:
        raise ArtifactError("ranking dataset registry checksum mismatch")
    rows = [row for row in dataset.rows if row.split_name == source_split]
    if not rows:
        raise ValueError(f"ranking dataset contains no {source_split} feature rows")
    configuration = extraction_configuration or {"histogram_bins": 10}
    identifier = _profile_id(
        model_version_id, dataset.feature_set_version, source_split, configuration
    )
    existing = await operations.get_reference_profile(identifier)
    if existing:
        return existing
    profiles = build_feature_profiles(rows, dataset.feature_order)
    start = min(row.prediction_timestamp for row in rows)
    end = max(row.prediction_timestamp for row in rows)
    destination = artifact_root / identifier
    destination.mkdir(parents=True, exist_ok=False)
    profile_path = destination / "profile.json"
    registry_source = Path(dataset_record.artifact_path) / "feature-registry.json"
    registry_path = destination / "feature-registry.json"
    profile_path.write_text(
        json.dumps(
            {
                "reference_profile_id": identifier,
                "model_version_id": model_version_id,
                "ranking_dataset_version_id": ranking_version,
                "feature_set_version": dataset.feature_set_version,
                "dataset_version_id": model.dataset_version_id,
                "source_split": source_split,
                "reference_window": [start.isoformat(), end.isoformat()],
                "sample_size": len(rows),
                "features": profiles,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    registry_path.write_bytes(registry_source.read_bytes())
    files = {
        name: sha256_file(destination / name) for name in ("profile.json", "feature-registry.json")
    }
    manifest_path = destination / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "artifact_schema_version": "drift-reference-v1",
                "code_version": os.getenv("NUDGEIQ_CODE_VERSION", "unknown"),
                "files": files,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    current = await operations.active_reference_profile(model_version_id)
    active_payload = load_reference_profile(current) if current else None
    candidate_payload = json.loads(profile_path.read_text())
    record = DriftReferenceProfile(
        reference_profile_id=identifier,
        model_version_id=model_version_id,
        feature_set_version=dataset.feature_set_version,
        dataset_version_id=model.dataset_version_id,
        source_split=source_split,
        reference_window_start=start,
        reference_window_end=end,
        extraction_configuration=configuration,
        comparison=compare_reference_profiles(candidate_payload, active_payload),
        sample_size=len(rows),
        artifact_path=str(destination),
        artifact_checksum=sha256_file(manifest_path),
        schema_version="drift-reference-v1",
        code_version=os.getenv("NUDGEIQ_CODE_VERSION", "unknown"),
        status=ReferenceProfileStatus.CANDIDATE.value,
    )
    await operations.add_reference_profile(record)
    await operations.commit()
    return record


def load_reference_profile(record: DriftReferenceProfile) -> dict[str, Any]:
    destination = Path(record.artifact_path)
    manifest_path = destination / "manifest.json"
    if not manifest_path.is_file() or sha256_file(manifest_path) != record.artifact_checksum:
        raise ArtifactError("reference profile manifest checksum mismatch")
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as error:
        raise ArtifactError("reference profile manifest is invalid") from error
    for name, expected in manifest.get("files", {}).items():
        if sha256_file(destination / name) != expected:
            raise ArtifactError(f"reference profile checksum failed: {name}")
    return dict(json.loads((destination / "profile.json").read_text()))


def compare_reference_profiles(
    candidate: dict[str, Any], active: dict[str, Any] | None
) -> dict[str, Any]:
    candidate_features = dict(candidate.get("features", {}))
    active_features = dict(active.get("features", {})) if active else {}
    missing = sorted(set(active_features) - set(candidate_features))
    added = sorted(set(candidate_features) - set(active_features))
    type_mismatches = sorted(
        name
        for name in set(active_features) & set(candidate_features)
        if active_features[name].get("type") != candidate_features[name].get("type")
    )
    numeric_differences: dict[str, Any] = {}
    categorical_differences: dict[str, Any] = {}
    missingness: dict[str, Any] = {}
    for name in sorted(set(candidate_features) & set(active_features)):
        first, second = active_features[name], candidate_features[name]
        missingness[name] = {
            "active": first.get("missing_count", 0) / max(1, first.get("count", 0)),
            "candidate": second.get("missing_count", 0) / max(1, second.get("count", 0)),
        }
        if second.get("type") == "numeric":
            numeric_differences[name] = {
                "mean_change": float(second.get("mean", 0)) - float(first.get("mean", 0)),
                "bin_compatible": first.get("histogram_bin_boundaries")
                == second.get("histogram_bin_boundaries"),
            }
        elif second.get("type") == "categorical":
            old, new = set(first.get("known_values", [])), set(second.get("known_values", []))
            categorical_differences[name] = {
                "added": sorted(new - old),
                "removed": sorted(old - new),
                "unseen_category_implications": sorted(new - old),
            }
    warnings = [
        *(f"missing required feature: {name}" for name in missing),
        *(f"feature type changed: {name}" for name in type_mismatches),
    ]
    return {
        "candidate_profile_id": candidate.get("reference_profile_id"),
        "active_profile_id": active.get("reference_profile_id") if active else None,
        "sample_size": {
            "candidate": candidate.get("sample_size"),
            "active": active.get("sample_size") if active else None,
        },
        "schema_differences": {
            "missing": missing,
            "added": added,
            "type_mismatches": type_mismatches,
        },
        "feature_coverage": len(candidate_features) / len(active_features)
        if active_features
        else 1.0,
        "missingness_comparison": missingness,
        "numeric_distribution_differences": numeric_differences,
        "categorical_vocabulary_differences": categorical_differences,
        "warnings": warnings,
        "approval_recommendation": "manual_review" if warnings else "compatible",
    }


async def approve_reference_profile(
    operations: MonitoringRepository, identifier: str, *, approved_by: str
) -> DriftReferenceProfile:
    record = await operations.get_reference_profile(identifier)
    if not record:
        raise LookupError("reference profile not found")
    if record.status != ReferenceProfileStatus.CANDIDATE.value:
        raise ValueError("only a candidate reference can be approved")
    profile = load_reference_profile(record)
    minimum = int(record.extraction_configuration.get("minimum_sample_size", 20))
    if record.sample_size < minimum:
        raise ValueError(f"reference profile sample size {record.sample_size} is below {minimum}")
    current = await operations.active_reference_profile(record.model_version_id)
    active_profile = load_reference_profile(current) if current else None
    comparison = compare_reference_profiles(profile, active_profile)
    if (
        comparison["schema_differences"]["missing"]
        or comparison["schema_differences"]["type_mismatches"]
    ):
        raise ValueError("reference profile is incompatible with the active feature registry")
    if current and current.dataset_version_id != record.dataset_version_id:
        raise ValueError("reference profile dataset is incompatible with the active reference")
    record.comparison = comparison
    if current:
        current.status = ReferenceProfileStatus.ARCHIVED.value
    record.status = ReferenceProfileStatus.ACTIVE.value
    record.approved_by = approved_by
    record.approved_at = datetime.now(UTC)
    await operations.commit()
    return record


async def reject_reference_profile(
    operations: MonitoringRepository,
    identifier: str,
    *,
    rejected_by: str,
    reason: str,
) -> DriftReferenceProfile:
    record = await operations.get_reference_profile(identifier)
    if not record:
        raise LookupError("reference profile not found")
    if record.status != ReferenceProfileStatus.CANDIDATE.value:
        raise ValueError("only a candidate reference can be rejected")
    if not reason.strip():
        raise ValueError("reference rejection requires a reason")
    record.status = ReferenceProfileStatus.REJECTED.value
    record.rejected_by = rejected_by
    record.rejected_at = datetime.now(UTC)
    record.rejection_reason = reason.strip()
    await operations.commit()
    return record


async def archive_reference_profile(
    operations: MonitoringRepository, identifier: str
) -> DriftReferenceProfile:
    record = await operations.get_reference_profile(identifier)
    if not record:
        raise LookupError("reference profile not found")
    if record.status not in {
        ReferenceProfileStatus.CANDIDATE.value,
        ReferenceProfileStatus.ACTIVE.value,
    }:
        raise ValueError("reference profile cannot be archived from its current state")
    record.status = ReferenceProfileStatus.ARCHIVED.value
    await operations.commit()
    return record


async def current_feature_values(
    models: RecommendationRepository,
    model_version_id: str,
    start: datetime,
    end: datetime,
) -> tuple[dict[str, list[Any]], dict[str, str]]:
    model = await models.get_model(model_version_id)
    if not model:
        raise LookupError("model not found")
    snapshots = await MonitoringRepository(models.session).feature_snapshots(
        model_version_id, start, end
    )
    if not snapshots:
        return {}, {
            "*": (
                "no live or replay pre-decision feature snapshots exist in the requested window; "
                "instrument the model input with its feature-set version"
            )
        }
    expected_feature_set = str(model.configuration.get("feature_set_version", ""))
    expected_registry = str(
        model.configuration.get("feature_registry_version", expected_feature_set)
    )
    expected_order = list(model.configuration.get("feature_order", []))
    for item in snapshots:
        if expected_feature_set and item.feature_set_version != expected_feature_set:
            return {}, {"*": "current snapshot feature-set version does not match model"}
        if expected_registry and item.feature_registry_version != expected_registry:
            return {}, {"*": "current snapshot feature-registry version does not match model"}
        if expected_order and item.feature_order != expected_order:
            return {}, {"*": "current snapshot feature ordering does not match model"}
        checksum_payload = {
            "recommendation_request_id": item.recommendation_request_id,
            "model_version_id": item.model_version_id,
            "entity_id": item.entity_id,
            "feature_set_version": item.feature_set_version,
            "feature_registry_version": item.feature_registry_version,
            "feature_order": item.feature_order,
            "features": item.features,
            "feature_types": item.feature_types,
            "missing_indicators": item.missing_indicators,
            "default_indicators": item.default_indicators,
            "prediction_timestamp": item.prediction_timestamp,
            "source": item.source,
            "schema_version": item.schema_version,
        }
        checksum = sha256(
            json.dumps(
                checksum_payload,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode()
        ).hexdigest()
        if checksum != item.snapshot_checksum:
            return {}, {"*": "current snapshot checksum verification failed"}
    feature_sets = {item.feature_set_version for item in snapshots}
    if len(feature_sets) != 1:
        return {}, {"*": "current window mixes feature-set versions"}
    names = snapshots[0].feature_order
    if any(item.feature_order != names for item in snapshots):
        return {}, {"*": "current feature ordering is inconsistent"}
    for item in snapshots:
        for name in names:
            value = item.features.get(name)
            expected_type = item.feature_types.get(name)
            actual_type = "null" if value is None else type(value).__name__
            if expected_type != actual_type:
                return {}, {name: "current snapshot feature type metadata is incompatible"}
    return {name: [item.features.get(name) for item in snapshots] for name in names}, {}

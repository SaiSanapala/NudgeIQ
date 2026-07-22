"""Checksummed Parquet ranking-dataset artifacts."""

import json
import platform
import shutil
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from nudgeiq.ranking.registry import FEATURE_ORDER, write_feature_registry
from nudgeiq.ranking.schemas import RankingDataset, RankingDatasetConfiguration, RankingRow
from nudgeiq.recommendation.artifacts import ArtifactError, sha256_file
from nudgeiq.recommendation.schemas import EligibilityPolicy


def ranking_dataset_version_id(
    dataset_version_id: str,
    retrieval_configuration_id: str,
    feature_set_version: str,
    configuration: dict[str, Any],
) -> str:
    payload = json.dumps(
        {
            "schema": "ranking-dataset-v1",
            "dataset": dataset_version_id,
            "retrieval": retrieval_configuration_id,
            "features": feature_set_version,
            "configuration": configuration,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return "ranking-dataset-" + sha256(payload.encode()).hexdigest()[:20]


def save_ranking_dataset(
    dataset: RankingDataset, path: Path, summary: dict[str, Any]
) -> dict[str, Any]:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite ranking dataset artifact: {path}")
    path.mkdir(parents=True)
    try:
        records = []
        for row in dataset.rows:
            record = row.as_record(dataset.feature_order)
            record["retrieval_sources"] = json.dumps(record["retrieval_sources"], sort_keys=True)
            record["source_model_versions"] = json.dumps(
                record["source_model_versions"], sort_keys=True
            )
            records.append(record)
        pq.write_table(pa.Table.from_pylist(records), path / "ranking.parquet", compression="zstd")
        write_feature_registry(path / "feature-registry.json")
        (path / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        files = {
            name: sha256_file(path / name)
            for name in ("ranking.parquet", "feature-registry.json", "summary.json")
        }
        manifest = {
            "artifact_schema_version": "ranking-dataset-v1",
            "created_at": datetime.now(UTC).isoformat(),
            "code_version": summary.get("code_version", "unknown"),
            "library_versions": {
                "python": platform.python_version(),
                "pyarrow": pa.__version__,
            },
            "dataset_version_id": dataset.dataset_version_id,
            "retrieval_configuration_id": dataset.retrieval_configuration_id,
            "feature_set_version": dataset.feature_set_version,
            "feature_order": list(dataset.feature_order),
            "configuration": dataset.configuration.as_dict(),
            "files": files,
        }
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        manifest["manifest_checksum"] = sha256_file(path / "manifest.json")
        return manifest
    except Exception:
        shutil.rmtree(path, ignore_errors=True)
        raise


def load_ranking_dataset(path: Path) -> tuple[RankingDataset, dict[str, Any]]:
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        raise ArtifactError("ranking dataset manifest is missing")
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as error:
        raise ArtifactError("ranking dataset manifest is invalid") from error
    for name, expected in manifest.get("files", {}).items():
        artifact = path / name
        if not artifact.is_file() or sha256_file(artifact) != expected:
            raise ArtifactError(f"ranking dataset checksum failed: {name}")
    feature_order = tuple(manifest.get("feature_order", ()))
    if feature_order != FEATURE_ORDER:
        raise ArtifactError("ranking dataset feature ordering is incompatible")
    config = manifest["configuration"]
    eligibility = config["eligibility"]
    configuration = RankingDatasetConfiguration(
        train_history_fraction=float(config["train_history_fraction"]),
        candidate_limit=int(config["candidate_limit"]),
        relevance_mode=config["relevance_mode"],
        label_horizon_hours=config["label_horizon_hours"],
        eligibility=EligibilityPolicy(
            exclude_inactive=eligibility["exclude_inactive"],
            exclude_purchased=eligibility["exclude_purchased"],
            exclude_all_interacted=eligibility["exclude_all_interacted"],
            exclusions=frozenset(eligibility["exclusions"]),
        ),
        random_seed=int(config["random_seed"]),
    )
    rows = []
    for record in pq.read_table(path / "ranking.parquet").to_pylist():
        features = {name: float(record[name]) for name in feature_order}
        rows.append(
            RankingRow(
                query_id=record["query_id"],
                user_id=record["user_id"],
                item_id=record["item_id"],
                split_name=record["split_name"],
                prediction_timestamp=record["prediction_timestamp"],
                label_window_start=record["label_window_start"],
                label_window_end=record["label_window_end"],
                label=int(record["label"]),
                features=features,
                retrieval_sources=tuple(json.loads(record["retrieval_sources"])),
                source_model_versions=json.loads(record["source_model_versions"]),
            )
        )
    dataset = RankingDataset(
        manifest["dataset_version_id"],
        manifest["retrieval_configuration_id"],
        manifest["feature_set_version"],
        feature_order,
        tuple(rows),
        configuration,
    )
    manifest["manifest_checksum"] = sha256_file(manifest_path)
    return dataset, manifest

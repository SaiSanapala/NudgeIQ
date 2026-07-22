"""Checksummed, isolated Parquet artifacts for uplift data and hidden truth."""

import json
import platform
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from nudgeiq.recommendation.artifacts import ArtifactError, sha256_file
from nudgeiq.uplift.schemas import (
    HiddenTruth,
    PromotionConfiguration,
    UpliftDataset,
    UpliftRow,
    validate_feature_order,
)


def save_uplift_dataset(dataset: UpliftDataset, path: Path) -> dict[str, Any]:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite uplift dataset artifact: {path}")
    path.mkdir(parents=True)
    try:
        pq.write_table(
            pa.Table.from_pylist([row.model_record() for row in dataset.rows]),
            path / "uplift.parquet",
            compression="zstd",
        )
        pq.write_table(
            pa.Table.from_pylist([truth.__dict__ for truth in dataset.hidden_truth]),
            path / "hidden-truth.parquet",
            compression="zstd",
        )
        files = {
            name: sha256_file(path / name) for name in ("uplift.parquet", "hidden-truth.parquet")
        }
        manifest = {
            "artifact_schema_version": "uplift-dataset-v1",
            "created_at": datetime.now(UTC).isoformat(),
            "library_versions": {
                "python": platform.python_version(),
                "pyarrow": pa.__version__,
            },
            "uplift_dataset_version_id": dataset.uplift_dataset_version_id,
            "source_dataset_version_id": dataset.source_dataset_version_id,
            "simulation_version": dataset.simulation_version,
            "feature_set_version": dataset.feature_set_version,
            "feature_order": list(dataset.feature_order),
            "promotion": dataset.promotion.as_dict(),
            "hidden_truth_isolated": True,
            "synthetic_causal_results": True,
            "files": files,
        }
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        manifest["manifest_checksum"] = sha256_file(path / "manifest.json")
        return manifest
    except Exception:
        shutil.rmtree(path, ignore_errors=True)
        raise


def load_uplift_dataset(
    path: Path, *, include_hidden_truth: bool = False
) -> tuple[UpliftDataset, dict[str, Any]]:
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        raise ArtifactError("uplift dataset manifest is missing")
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as error:
        raise ArtifactError("uplift dataset manifest is invalid") from error
    for name, expected in manifest.get("files", {}).items():
        file_path = path / name
        if not file_path.is_file() or sha256_file(file_path) != expected:
            raise ArtifactError(f"uplift dataset checksum failed: {name}")
    feature_order = tuple(manifest["feature_order"])
    validate_feature_order(feature_order)
    records = pq.read_table(path / "uplift.parquet").to_pylist()
    rows = tuple(
        UpliftRow(
            record["context_id"],
            record["user_id"],
            record["item_id"],
            record["decision_timestamp"],
            record["split_name"],
            int(record["treatment"]),
            int(record["observed_outcome"]),
            float(record["expected_order_value"]),
            float(record["treatment_cost"]),
            float(record["realized_revenue"]),
            float(record["realized_profit"]),
            float(record["assignment_probability"]),
            {name: float(record[name]) for name in feature_order},
        )
        for record in records
    )
    truths = (
        tuple(
            HiddenTruth(**record)
            for record in pq.read_table(path / "hidden-truth.parquet").to_pylist()
        )
        if include_hidden_truth
        else ()
    )
    dataset = UpliftDataset(
        manifest["uplift_dataset_version_id"],
        manifest["source_dataset_version_id"],
        manifest["simulation_version"],
        manifest["feature_set_version"],
        feature_order,
        rows,
        truths,
        PromotionConfiguration(**manifest["promotion"]),
    )
    manifest["manifest_checksum"] = sha256_file(manifest_path)
    return dataset, manifest

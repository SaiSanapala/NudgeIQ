"""Checksummed monitoring report artifacts."""

import csv
import json
from pathlib import Path
from typing import Any, cast

from nudgeiq.recommendation.artifacts import ArtifactError, sha256_file


def write_monitoring_report(
    path: Path, summary: dict[str, Any], metrics: list[dict[str, Any]], alerts: list[dict[str, Any]]
) -> dict[str, Any]:
    if path.exists():
        manifest = verify_monitoring_report(path)
        if json.loads((path / "summary.json").read_text()) == summary:
            return manifest
        raise FileExistsError(f"monitoring artifact already exists with different content: {path}")
    path.mkdir(parents=True)
    (path / "summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2, default=str) + "\n"
    )
    (path / "alerts.json").write_text(
        json.dumps(alerts, sort_keys=True, indent=2, default=str) + "\n"
    )
    with (path / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "name",
                "value",
                "status",
                "severity",
                "threshold",
                "sample_size",
                "segment",
            ),
        )
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in writer.fieldnames} for row in metrics)
    (path / "report.md").write_text(
        "# Monitoring report\n\n"
        f"- Type: `{summary['monitoring_type']}`\n"
        f"- Status: `{summary['status']}`\n"
        f"- Window: `{summary['window']['start']}` to `{summary['window']['end']}`\n"
        f"- Metrics: {len(metrics)}\n- Alerts: {len(alerts)}\n"
    )
    files = {
        name: sha256_file(path / name)
        for name in ("summary.json", "metrics.csv", "alerts.json", "report.md")
    }
    manifest = {"artifact_schema_version": "monitoring-v1", "files": files}
    (path / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    manifest["manifest_checksum"] = sha256_file(path / "manifest.json")
    return manifest


def verify_monitoring_report(path: Path) -> dict[str, Any]:
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        raise ArtifactError("monitoring manifest is missing")
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as error:
        raise ArtifactError("monitoring manifest is invalid") from error
    for name, expected in manifest.get("files", {}).items():
        file_path = path / name
        if not file_path.is_file() or sha256_file(file_path) != expected:
            raise ArtifactError(f"monitoring artifact checksum failed: {name}")
    manifest["manifest_checksum"] = sha256_file(manifest_path)
    return cast(dict[str, Any], manifest)

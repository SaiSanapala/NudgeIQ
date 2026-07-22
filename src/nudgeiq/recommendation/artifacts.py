"""Local, checksummed model artifacts; deliberately no remote artifact service."""

import hashlib
import json
import pickle
import platform
import time
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")
_MODEL_CACHE: dict[tuple[str, str], Any] = {}


class ArtifactError(RuntimeError):
    """Raised when an artifact is missing, malformed, or corrupted."""


def _library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in (
        "implicit",
        "lightgbm",
        "numpy",
        "pyarrow",
        "scikit-learn",
        "scipy",
        "sqlalchemy",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return versions


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_model(model: Any, path: str | Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Write a versioned artifact atomically enough to never overwrite a run."""
    directory = Path(path)
    if directory.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact: {directory}")
    directory.mkdir(parents=True)
    state_path = directory / "model.pkl"
    try:
        with state_path.open("wb") as file:
            pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)
        files = {"model.pkl": sha256_file(state_path)}
        writer = getattr(model, "write_artifact_files", None)
        if callable(writer):
            for relative in writer(directory):
                artifact_file = directory / relative
                if not artifact_file.is_file():
                    raise ArtifactError(f"model declared missing artifact file: {relative}")
                files[relative] = sha256_file(artifact_file)
        manifest = {
            "artifact_schema_version": "v1",
            "created_at": datetime.now(UTC).isoformat(),
            "library_versions": _library_versions(),
            "model_name": model.model_name,
            "model_version": model.model_version,
            "files": files,
            **metadata,
        }
        manifest_path = directory / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        manifest["manifest_checksum"] = sha256_file(manifest_path)
        return manifest
    except Exception:
        # Keep evidence of a failed write for debugging; callers must mark registry failed.
        raise


def load_model(path: str | Path, expected_type: type[T] | None = None) -> tuple[T, dict[str, Any]]:  # noqa: UP047
    started = time.perf_counter()
    directory = Path(path)
    manifest_path = directory / "manifest.json"
    state_path = directory / "model.pkl"
    if not manifest_path.is_file() or not state_path.is_file():
        raise ArtifactError(f"artifact is incomplete: {directory}")
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as error:
        raise ArtifactError(f"artifact manifest is invalid: {directory}") from error
    files = manifest.get("files", {})
    if not isinstance(files, dict) or "model.pkl" not in files:
        raise ArtifactError(f"artifact manifest has no model checksum: {directory}")
    for relative, expected in files.items():
        artifact_file = directory / relative
        if not artifact_file.is_file() or not isinstance(expected, str):
            raise ArtifactError(f"artifact is incomplete: {directory}")
        if sha256_file(artifact_file) != expected:
            raise ArtifactError(f"artifact checksum verification failed: {directory}")
    manifest_checksum = sha256_file(manifest_path)
    cache_key = (str(directory.resolve()), manifest_checksum)
    model = _MODEL_CACHE.get(cache_key)
    cache_status = "hit" if model is not None else "miss"
    if model is None:
        try:
            with state_path.open("rb") as file:
                model = pickle.load(file)  # noqa: S301 - local, checksummed artifacts only.
        except (EOFError, ImportError, AttributeError, pickle.UnpicklingError) as error:
            raise ArtifactError(f"artifact model state cannot be loaded: {directory}") from error
        _MODEL_CACHE[cache_key] = model
    if expected_type is not None and not isinstance(model, expected_type):
        raise ArtifactError(
            f"artifact contains {type(model).__name__}, expected {expected_type.__name__}"
        )
    if manifest.get("model_version") != model.model_version:
        raise ArtifactError("artifact manifest model version does not match serialized model")
    manifest["manifest_checksum"] = manifest_checksum
    from nudgeiq.monitoring.prometheus import ARTIFACT_LATENCY, ARTIFACT_LOADS

    ARTIFACT_LOADS.labels("model", cache_status).inc()
    ARTIFACT_LATENCY.labels("model").observe(time.perf_counter() - started)
    return model, manifest

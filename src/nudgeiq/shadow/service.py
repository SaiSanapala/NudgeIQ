"""Deterministic live shadow sampling and best-effort background execution."""

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from nudgeiq.database.session import Database
from nudgeiq.models.operations import ShadowDeployment, ShadowDeploymentStatus, ShadowRun
from nudgeiq.monitoring.prometheus import record_operation
from nudgeiq.monitoring.repositories import MonitoringRepository
from nudgeiq.pipelines.shadow import compare_outputs
from nudgeiq.recommendation.artifacts import ArtifactError, load_model, sha256_file
from nudgeiq.recommendation.schemas import EligibilityPolicy
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.retrieval.service import load_generator
from nudgeiq.shadow.schemas import ShadowDeploymentConfiguration

logger = logging.getLogger(__name__)


def _identifier(prefix: str, payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return f"{prefix}-{sha256(encoded.encode()).hexdigest()[:20]}"


def shadow_sample_bucket(deployment_id: str, user_id: str, request_id: str) -> int:
    digest = sha256(f"{deployment_id}:{user_id}:{request_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 10_000


def should_shadow(deployment_id: str, user_id: str, request_id: str, basis_points: int) -> bool:
    if not 0 <= basis_points <= 10_000:
        raise ValueError("shadow traffic basis points must be between 0 and 10000")
    return shadow_sample_bucket(deployment_id, user_id, request_id) < basis_points


async def create_shadow_deployment(
    operations: MonitoringRepository,
    models: RecommendationRepository,
    configuration: ShadowDeploymentConfiguration,
) -> ShadowDeployment:
    active = await models.get_retrieval_configuration(configuration.active_retrieval_configuration)
    shadow = await models.get_retrieval_configuration(configuration.shadow_retrieval_configuration)
    if not active or not shadow:
        raise ValueError("both active and shadow retrieval configurations must exist")
    if active.dataset_version_id != shadow.dataset_version_id:
        raise ValueError("active and shadow retrieval configurations must use one dataset")
    for identifier in (configuration.active_model_version, configuration.shadow_model_version):
        model = await models.get_model(identifier)
        if not model or not model.artifact_path:
            raise ValueError(f"shadow deployment model is unavailable: {identifier}")
        _, manifest = load_model(model.artifact_path)
        if manifest["manifest_checksum"] != model.artifact_checksum:
            raise ArtifactError(f"shadow deployment model checksum mismatch: {identifier}")
        if model.dataset_version_id != active.dataset_version_id:
            raise ValueError("shadow deployment model dataset mismatch")
    payload = configuration.model_dump(mode="json")
    identifier = _identifier("shadow-deployment", payload)
    existing = await operations.get_shadow_deployment(identifier)
    if existing:
        return existing
    record = ShadowDeployment(
        shadow_deployment_id=identifier,
        model_family=configuration.model_family,
        active_model_version_id=configuration.active_model_version,
        shadow_model_version_id=configuration.shadow_model_version,
        active_retrieval_configuration_id=configuration.active_retrieval_configuration,
        shadow_retrieval_configuration_id=configuration.shadow_retrieval_configuration,
        enabled=False,
        traffic_basis_points=round(configuration.traffic_percentage * 100),
        eligibility_configuration=configuration.eligibility,
        start_at=configuration.start_at,
        end_at=configuration.end_at,
        status=ShadowDeploymentStatus.DRAFT.value,
        configuration=configuration.configuration,
    )
    await operations.add_shadow_deployment(record)
    await operations.commit()
    return record


async def transition_shadow_deployment(
    operations: MonitoringRepository,
    identifier: str,
    target: ShadowDeploymentStatus,
) -> ShadowDeployment:
    record = await operations.get_shadow_deployment(identifier)
    if not record:
        raise LookupError("shadow deployment not found")
    allowed = {
        ShadowDeploymentStatus.DRAFT: {
            ShadowDeploymentStatus.ACTIVE,
            ShadowDeploymentStatus.CANCELLED,
        },
        ShadowDeploymentStatus.ACTIVE: {
            ShadowDeploymentStatus.PAUSED,
            ShadowDeploymentStatus.COMPLETED,
            ShadowDeploymentStatus.CANCELLED,
        },
        ShadowDeploymentStatus.PAUSED: {
            ShadowDeploymentStatus.ACTIVE,
            ShadowDeploymentStatus.COMPLETED,
            ShadowDeploymentStatus.CANCELLED,
        },
    }
    current = ShadowDeploymentStatus(record.status)
    if target not in allowed.get(current, set()):
        raise ValueError(f"invalid shadow deployment transition: {current} -> {target}")
    record.status = target.value
    record.enabled = target is ShadowDeploymentStatus.ACTIVE
    await operations.commit()
    # ``updated_at`` is server-generated and is expired by SQLAlchemy after the
    # UPDATE; refresh it while still inside the async greenlet before an API
    # serializer reads the record.
    await operations.session.refresh(record)
    return record


def _policy(configuration: dict[str, Any]) -> EligibilityPolicy:
    return EligibilityPolicy(
        exclude_inactive=bool(configuration.get("exclude_inactive", True)),
        exclude_purchased=bool(configuration.get("exclude_purchased", True)),
        exclude_all_interacted=bool(configuration.get("exclude_all_interacted", False)),
        exclusions=frozenset(str(item) for item in configuration.get("exclusions", [])),
    )


async def prepare_shadow_run(
    operations: MonitoringRepository,
    *,
    request_id: str,
    user_id: str,
    active_retrieval_configuration_id: str,
    active_ranking_model_version_id: str | None,
    active_items: list[dict[str, Any]],
    active_latency_ms: float,
    at: datetime,
) -> ShadowRun | None:
    deployment = await operations.active_shadow_deployment(active_retrieval_configuration_id, at)
    if not deployment:
        record_operation("shadow_skip", "no_active_deployment")
        return None
    included = {
        str(value) for value in deployment.eligibility_configuration.get("include_user_ids", [])
    }
    excluded = {
        str(value) for value in deployment.eligibility_configuration.get("exclude_user_ids", [])
    }
    if user_id in excluded or (included and user_id not in included):
        record_operation("shadow_skip", "ineligible")
        return None
    if not should_shadow(
        deployment.shadow_deployment_id,
        user_id,
        request_id,
        deployment.traffic_basis_points,
    ):
        record_operation("shadow_skip", "sampling_exclusion")
        return None
    identifier = _identifier("shadow", [deployment.shadow_deployment_id, request_id])
    existing = await operations.get_shadow(identifier)
    if existing:
        return existing
    record = ShadowRun(
        shadow_run_id=identifier,
        shadow_deployment_id=deployment.shadow_deployment_id,
        recommendation_request_id=request_id,
        active_model_version_id=deployment.active_model_version_id,
        shadow_model_version_id=deployment.shadow_model_version_id,
        active_retrieval_configuration_id=active_retrieval_configuration_id,
        shadow_retrieval_configuration_id=deployment.shadow_retrieval_configuration_id,
        active_ranking_model_version_id=active_ranking_model_version_id,
        shadow_ranking_model_version_id=deployment.configuration.get(
            "shadow_ranking_model_version_id"
        ),
        shown_to_user=False,
        status="pending",
        active_output={
            "items": active_items,
            "latency_ms": active_latency_ms,
            "shown_to_user": True,
        },
        shadow_output={"items": [], "shown_to_user": False},
        metrics={"sampled": True, "eligible": True},
        generated_at=datetime.now(UTC),
    )
    await operations.add_shadow(record)
    await operations.commit()
    return record


async def _generate_shadow(
    models: RecommendationRepository,
    deployment: ShadowDeployment,
    user_id: str,
    limit: int,
    context_id: str,
) -> tuple[dict[str, Any], float]:
    started = time.perf_counter()
    retrieval, generator = await load_generator(
        models, deployment.shadow_retrieval_configuration_id
    )
    summary = generator.generate(
        user_id, limit, _policy(deployment.eligibility_configuration), context_id
    )
    items = [
        {
            "item_id": candidate.item_id,
            "rank": rank,
            "score": sum(candidate.normalized_source_scores.values()),
            "retrieval_sources": list(candidate.retrieval_sources),
            "source_scores": candidate.source_scores,
            "source_ranks": candidate.source_ranks,
            "source_model_versions": candidate.model_versions,
            "fallback": any(
                value == "global_popularity_fallback"
                for value in candidate.source_retrieval_types.values()
            ),
        }
        for rank, candidate in enumerate(summary.candidates, start=1)
    ]
    return (
        {
            "items": items,
            "shown_to_user": False,
            "dataset_version_id": retrieval.dataset_version_id,
            "retrieval_configuration_id": retrieval.retrieval_configuration_id,
            "source_model_versions": retrieval.source_model_versions,
            "feature_set_version": deployment.configuration.get("shadow_feature_set_version"),
        },
        (time.perf_counter() - started) * 1000,
    )


def _write_shadow_artifact(root: Path, run: ShadowRun) -> str:
    destination = root / run.shadow_run_id
    destination.mkdir(parents=True, exist_ok=True)
    summary_path = destination / "summary.json"
    report_path = destination / "report.md"
    summary = {
        "shadow_run_id": run.shadow_run_id,
        "deployment_id": run.shadow_deployment_id,
        "status": run.status,
        "shown_to_user": False,
        "active_output": run.active_output,
        "shadow_output": run.shadow_output,
        "metrics": run.metrics,
        "error": run.error_message,
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    report_path.write_text(
        "# Automatic shadow result\n\n"
        "The shadow output was not shown and cannot measure online lift.\n"
    )
    files = {name: sha256_file(destination / name) for name in ("summary.json", "report.md")}
    manifest_path = destination / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {"artifact_schema_version": "automatic-shadow-v1", "files": files},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    run.artifact_path = str(destination)
    run.artifact_checksum = sha256_file(manifest_path)
    return run.artifact_checksum


def load_shadow_artifact(run: ShadowRun, artifact_root: Path | None = None) -> dict[str, Any]:
    if not run.artifact_path or not run.artifact_checksum:
        raise ArtifactError("shadow artifact is unavailable")
    destination = Path(run.artifact_path).resolve()
    if artifact_root and not destination.is_relative_to(artifact_root.resolve()):
        raise ArtifactError("shadow artifact path is outside the configured root")
    manifest_path = destination / "manifest.json"
    if not manifest_path.is_file() or sha256_file(manifest_path) != run.artifact_checksum:
        raise ArtifactError("shadow artifact manifest checksum mismatch")
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as error:
        raise ArtifactError("shadow artifact manifest is invalid") from error
    for name, expected in manifest.get("files", {}).items():
        path = (destination / name).resolve()
        if not path.is_relative_to(destination) or not path.is_file() or path.is_symlink():
            raise ArtifactError(f"shadow artifact file is unsafe or missing: {name}")
        if sha256_file(path) != expected:
            raise ArtifactError(f"shadow artifact checksum failed: {name}")
    try:
        return dict(json.loads((destination / "summary.json").read_text()))
    except (OSError, json.JSONDecodeError) as error:
        raise ArtifactError("shadow summary is invalid") from error


@dataclass(frozen=True)
class ShadowRetentionPolicy:
    maximum_age_days: int = 7
    failed_maximum_age_days: int = 30
    maximum_execution_count: int = 1000
    maximum_total_bytes: int = 1_073_741_824


def _directory_size(path: Path) -> int:
    return sum(
        item.stat().st_size for item in path.rglob("*") if item.is_file() and not item.is_symlink()
    )


async def cleanup_shadow_artifacts(
    operations: MonitoringRepository,
    artifact_root: Path,
    policy: ShadowRetentionPolicy,
    *,
    dry_run: bool,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Bound detailed payloads while retaining database summaries and investigation records."""
    resolved_root = artifact_root.resolve()
    current = now or datetime.now(UTC)
    candidates: list[tuple[ShadowRun, Path, int, datetime]] = []
    for run in await operations.list_shadows():
        if run.status in {"pending", "running"} or run.metrics.get("active_investigation"):
            continue
        if not run.artifact_path:
            continue
        path = Path(run.artifact_path).resolve()
        if not path.is_relative_to(resolved_root) or path == resolved_root or path.is_symlink():
            continue
        if path.is_dir():
            candidates.append((run, path, _directory_size(path), run.generated_at))
    candidates.sort(
        key=lambda item: (item[3], item[0].shadow_run_id),
        reverse=True,
    )
    remove_indexes: set[int] = set()
    retained_indexes: list[int] = []
    retained_bytes = 0
    for position, (candidate_run, _, size, generated_at) in enumerate(candidates):
        age = (current - generated_at).days
        age_limit = (
            policy.failed_maximum_age_days
            if candidate_run.status != "completed"
            else policy.maximum_age_days
        )
        if age > age_limit or position >= policy.maximum_execution_count:
            remove_indexes.add(position)
        else:
            retained_indexes.append(position)
            retained_bytes += size
    for position in reversed(retained_indexes):
        if retained_bytes <= policy.maximum_total_bytes:
            break
        remove_indexes.add(position)
        retained_bytes -= candidates[position][2]

    actions: list[dict[str, Any]] = []
    for position, (candidate_run, path, size, _) in enumerate(candidates):
        if position not in remove_indexes:
            continue
        actions.append(
            {
                "shadow_run_id": candidate_run.shadow_run_id,
                "path": str(path),
                "bytes": size,
            }
        )
        if not dry_run:
            for item in sorted(path.rglob("*"), reverse=True):
                if item.is_symlink() or item.is_file():
                    item.unlink()
                elif item.is_dir():
                    item.rmdir()
            path.rmdir()
            candidate_run.metrics = {
                **candidate_run.metrics,
                "detailed_artifact_retained": False,
                "retention_cleaned_at": current.isoformat(),
                "retention_cleaned_bytes": size,
            }
            candidate_run.artifact_path = None
            candidate_run.artifact_checksum = None
    if not dry_run:
        await operations.commit()
    return {
        "dry_run": dry_run,
        "eligible_artifacts": len(candidates),
        "actions": actions,
        "reclaimed_bytes": sum(item["bytes"] for item in actions),
        "retained_bytes": retained_bytes,
        "policy": policy.__dict__,
    }


async def execute_shadow_run(
    database_url: str,
    run_id: str,
    user_id: str,
    limit: int,
    *,
    timeout_seconds: float,
    artifact_root: str,
) -> None:
    database = Database(database_url)
    try:
        async with database.session_factory() as session:
            operations = MonitoringRepository(session)
            models = RecommendationRepository(session)
            run = await operations.get_shadow(run_id)
            if not run or run.status == "completed":
                return
            deployment = await operations.get_shadow_deployment(run.shadow_deployment_id or "")
            if not deployment:
                raise LookupError("shadow deployment disappeared")
            try:
                output, latency_ms = await asyncio.wait_for(
                    _generate_shadow(models, deployment, user_id, limit, run_id),
                    timeout=timeout_seconds,
                )
                active_items = [str(item["item_id"]) for item in run.active_output["items"]]
                shadow_items = [str(item["item_id"]) for item in output["items"]]
                metrics = compare_outputs(active_items, shadow_items)
                active_fallback = any(
                    bool(item.get("fallback")) for item in run.active_output["items"]
                )
                shadow_fallback = any(bool(item.get("fallback")) for item in output["items"])
                run.shadow_output = output
                run.latency_ms = latency_ms
                run.metrics = {
                    **metrics,
                    "sampled": True,
                    "eligible": True,
                    "timeout": False,
                    "active_latency_ms": float(run.active_output["latency_ms"]),
                    "shadow_latency_ms": latency_ms,
                    "latency_difference_ms": latency_ms - float(run.active_output["latency_ms"]),
                    "fallback_disagreement": active_fallback != shadow_fallback,
                }
                run.status = "completed"
            except TimeoutError:
                run.status = "timed_out"
                run.error_message = f"shadow execution exceeded {timeout_seconds:.3f}s"
                run.metrics = {**run.metrics, "timeout": True}
            except Exception as error:
                run.status = "failed"
                run.error_message = str(error)[:2000]
            _write_shadow_artifact(Path(artifact_root), run)
            await operations.commit()
    except Exception:
        logger.exception("automatic shadow execution failed", extra={"shadow_run_id": run_id})
    finally:
        await database.dispose()

"""Registry-backed construction and validation of unified candidate retrieval."""

import json
import time
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from nudgeiq.models.data import SplitName
from nudgeiq.models.recommendation import AnalysisRun, RetrievalConfiguration, TrainingStatus
from nudgeiq.recommendation.artifacts import ArtifactError, load_model, sha256_file
from nudgeiq.recommendation.schemas import EligibilityPolicy
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.retrieval.analysis import ablation_combinations, evaluate_ablation
from nudgeiq.retrieval.evaluator import evaluate_candidates, write_evaluation_report
from nudgeiq.retrieval.generator import CandidateGenerator


def retrieval_configuration_id(
    dataset_version_id: str, source_model_versions: dict[str, str], configuration: dict[str, Any]
) -> str:
    payload = json.dumps(
        {
            "schema_version": "retrieval-v1",
            "dataset": dataset_version_id,
            "sources": source_model_versions,
            "configuration": configuration,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"retrieval-{sha256(payload.encode()).hexdigest()[:20]}"


async def create_retrieval_configuration(
    repository: RecommendationRepository,
    *,
    name: str,
    dataset_version_id: str,
    source_model_versions: dict[str, str],
    budgets: dict[str, int],
    artifact_root: Path,
    eligibility: EligibilityPolicy,
) -> RetrievalConfiguration:
    if set(source_model_versions) != set(budgets):
        raise ValueError("each retrieval source must have exactly one budget")
    records = {}
    for source, version in source_model_versions.items():
        record = await repository.get_model(version)
        if record is None or record.training_status is not TrainingStatus.COMPLETED:
            raise ValueError(f"source {source} is not a completed model")
        if record.dataset_version_id != dataset_version_id:
            raise ValueError("retrieval sources cannot mix dataset versions")
        records[source] = record
    config = {
        "budgets": budgets,
        "normalization": "reciprocal_rank",
        "eligibility": {
            "exclude_inactive": eligibility.exclude_inactive,
            "exclude_purchased": eligibility.exclude_purchased,
            "exclude_all_interacted": eligibility.exclude_all_interacted,
            "exclusions": sorted(eligibility.exclusions),
        },
    }
    identifier = retrieval_configuration_id(dataset_version_id, source_model_versions, config)
    if await repository.get_retrieval_configuration(identifier):
        raise FileExistsError(f"retrieval configuration already exists: {identifier}")
    loaded: dict[str, Any] = {}
    for source, record in records.items():
        if not record.artifact_path:
            raise ValueError(f"source {source} has no artifact")
        model: Any
        model, manifest = load_model(record.artifact_path)
        if manifest["manifest_checksum"] != record.artifact_checksum:
            raise ArtifactError("source artifact does not match model registry")
        loaded[source] = model
    first = next(iter(records.values()))
    destination = artifact_root / identifier
    destination.mkdir(parents=True, exist_ok=False)
    manifest_path = destination / "manifest.json"
    manifest = {
        "artifact_schema_version": "retrieval-v1",
        "created_at": datetime.now(UTC).isoformat(),
        "dataset_version_id": dataset_version_id,
        "source_model_versions": source_model_versions,
        "configuration": config,
        "split_configuration": first.split_configuration,
    }
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    checksum = sha256_file(manifest_path)
    retrieval_record = RetrievalConfiguration(
        retrieval_configuration_id=identifier,
        name=name,
        dataset_version_id=dataset_version_id,
        split_configuration=first.split_configuration,
        source_model_versions=source_model_versions,
        configuration=config,
        artifact_path=str(destination),
        artifact_checksum=checksum,
        status=TrainingStatus.COMPLETED,
    )
    await repository.create_retrieval_configuration(retrieval_record)
    await repository.commit()
    # Instantiate once so corrupt source artifacts fail before registry completion.
    CandidateGenerator(loaded, source_model_versions, dataset_version_id, budgets)
    return retrieval_record


async def load_generator(
    repository: RecommendationRepository, retrieval_configuration_id: str
) -> tuple[RetrievalConfiguration, CandidateGenerator]:
    record = await repository.get_retrieval_configuration(retrieval_configuration_id)
    if record is None or record.status is not TrainingStatus.COMPLETED or not record.artifact_path:
        raise ValueError("completed retrieval configuration is required")
    manifest_path = Path(record.artifact_path) / "manifest.json"
    if not manifest_path.is_file() or sha256_file(manifest_path) != record.artifact_checksum:
        raise ArtifactError("retrieval artifact checksum verification failed")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("dataset_version_id") != record.dataset_version_id:
        raise ArtifactError("retrieval artifact dataset version mismatch")
    models: dict[str, Any] = {}
    for source, version in record.source_model_versions.items():
        model_record = await repository.get_model(version)
        if not model_record or not model_record.artifact_path:
            raise ArtifactError(f"retrieval source model unavailable: {source}")
        model: Any
        model, artifact_manifest = load_model(model_record.artifact_path)
        if artifact_manifest["manifest_checksum"] != model_record.artifact_checksum:
            raise ArtifactError(f"retrieval source checksum mismatch: {source}")
        models[source] = model
    return record, CandidateGenerator(
        models,
        record.source_model_versions,
        record.dataset_version_id,
        record.configuration["budgets"],
    )


async def evaluate_persisted_retrieval(
    repository: RecommendationRepository,
    retrieval_configuration_id: str,
    evaluated_split: SplitName,
    policy: EligibilityPolicy,
    relevance_mode: str = "purchase",
) -> dict[str, Any]:
    if evaluated_split not in {SplitName.VALIDATION, SplitName.TEST}:
        raise ValueError("evaluated split must be validation or test")
    record, generator = await load_generator(repository, retrieval_configuration_id)
    train = await repository.load_training_data(record.dataset_version_id)
    future = await repository.load_split(record.dataset_version_id, evaluated_split)
    report = evaluate_candidates(
        generator, train.events, future.events, policy, relevance_mode=relevance_mode
    )
    report["dataset_version_id"] = record.dataset_version_id
    report["retrieval_configuration_id"] = retrieval_configuration_id
    report["evaluated_split"] = evaluated_split.value
    report["eligibility"] = record.configuration["eligibility"]
    if not record.artifact_path:
        raise ArtifactError("retrieval artifact is unavailable")
    write_evaluation_report(record.artifact_path, report)
    return report


async def run_retrieval_ablations(
    repository: RecommendationRepository,
    *,
    dataset_version_id: str,
    source_model_versions: dict[str, str],
    budgets: dict[str, int],
    artifact_root: Path,
    policy: EligibilityPolicy,
) -> dict[str, Any]:
    """Validation-only source combinations; individual candidates remain artifact-local."""
    if set(source_model_versions) != set(budgets):
        raise ValueError("each ablation source requires a budget")
    train = await repository.load_training_data(dataset_version_id)
    future = await repository.load_split(dataset_version_id, SplitName.VALIDATION)
    payload = json.dumps(
        {"dataset": dataset_version_id, "sources": source_model_versions, "budgets": budgets},
        sort_keys=True,
    )
    run_id = f"retrieval-ablation-{sha256(payload.encode()).hexdigest()[:20]}"
    if await repository.get_analysis_run(run_id):
        raise FileExistsError(f"ablation run already exists: {run_id}")
    destination = artifact_root / run_id
    destination.mkdir(parents=True, exist_ok=False)
    run = AnalysisRun(
        run_id=run_id,
        run_type="retrieval_ablation",
        dataset_version_id=dataset_version_id,
        evaluated_split="validation",
        status=TrainingStatus.RUNNING,
        configuration={"sources": source_model_versions, "budgets": budgets},
        summary=None,
        artifact_path=str(destination),
        artifact_checksum=None,
    )
    await repository.create_analysis_run(run)
    await repository.commit()
    try:
        models: dict[str, Any] = {}
        for source, version in source_model_versions.items():
            record = await repository.get_model(version)
            if (
                not record
                or record.dataset_version_id != dataset_version_id
                or not record.artifact_path
            ):
                raise ValueError(f"invalid ablation source: {source}")
            model: Any
            model, manifest = load_model(record.artifact_path)
            if manifest["manifest_checksum"] != record.artifact_checksum:
                raise ArtifactError(f"corrupt ablation source: {source}")
            models[source] = model
        combinations = ablation_combinations(set(models))
        results: dict[str, Any] = {}
        for name, included in combinations.items():
            began = time.perf_counter()
            result = evaluate_ablation(
                {source: models[source] for source in included},
                {source: source_model_versions[source] for source in included},
                {source: budgets[source] for source in included},
                train.events,
                future.events,
                policy,
            )
            result["runtime_seconds"] = time.perf_counter() - began
            results[name] = result
        selected_name = max(
            results,
            key=lambda name: (
                results[name]["metrics"].get("candidate_recall@100", 0.0),
                results[name]["user_coverage"],
                -len(combinations[name]),
                name,
            ),
        )
        selected_sources = {
            source: source_model_versions[source] for source in combinations[selected_name]
        }
        selected_budgets = {source: budgets[source] for source in combinations[selected_name]}
        selection_configuration = {
            "budgets": selected_budgets,
            "normalization": "reciprocal_rank",
            "eligibility": {
                "exclude_inactive": policy.exclude_inactive,
                "exclude_purchased": policy.exclude_purchased,
                "exclude_all_interacted": policy.exclude_all_interacted,
                "exclusions": sorted(policy.exclusions),
            },
            "selected_by_ablation_run": run_id,
        }
        selected_id = retrieval_configuration_id(
            dataset_version_id, selected_sources, selection_configuration
        )
        selected_record = await repository.get_retrieval_configuration(selected_id)
        if selected_record is None:
            selected_destination = destination / "selected-retrieval" / selected_id
            selected_destination.mkdir(parents=True)
            selected_manifest_path = selected_destination / "manifest.json"
            selected_manifest_path.write_text(
                json.dumps(
                    {
                        "artifact_schema_version": "retrieval-v1",
                        "dataset_version_id": dataset_version_id,
                        "source_model_versions": selected_sources,
                        "configuration": selection_configuration,
                        "split_configuration": train.split_configuration,
                        "validation_evidence": {
                            "ablation_run_id": run_id,
                            "configuration": selected_name,
                            "metrics": results[selected_name],
                        },
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
            selected_record = RetrievalConfiguration(
                retrieval_configuration_id=selected_id,
                name=f"selected-by-{run_id}",
                dataset_version_id=dataset_version_id,
                split_configuration=train.split_configuration,
                source_model_versions=selected_sources,
                configuration=selection_configuration,
                artifact_path=str(selected_destination),
                artifact_checksum=sha256_file(selected_manifest_path),
                status=TrainingStatus.COMPLETED,
            )
            await repository.create_retrieval_configuration(selected_record)
        summary = {
            "run_id": run_id,
            "label": (
                "validation-only retrieval analysis; synthetic results are "
                "functional verification only"
            ),
            "dataset_version_id": dataset_version_id,
            "source_model_versions": source_model_versions,
            "results": results,
            "selected_configuration": {
                "name": selected_name,
                "sources": combinations[selected_name],
                "retrieval_configuration_id": selected_id,
            },
            "selection": "Recall@100, user coverage, fewer sources, lexical name",
        }
        (destination / "results.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        (destination / "summary.md").write_text(
            f"# Retrieval ablations\n\nSelected `{selected_name}` using validation "
            "Candidate Recall@100.\n"
        )
        overlap = results["all_sources"]["source_overlap"]
        (destination / "source-overlap.json").write_text(
            json.dumps(overlap, indent=2, sort_keys=True) + "\n"
        )
        manifest_path = destination / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "schema": "retrieval-ablation-v1",
                    "run_id": run_id,
                    "files": {
                        name: sha256((destination / name).read_bytes()).hexdigest()
                        for name in ("results.json", "summary.md", "source-overlap.json")
                    },
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        run.status = TrainingStatus.COMPLETED
        run.summary = summary
        run.artifact_checksum = sha256(manifest_path.read_bytes()).hexdigest()
        await repository.commit()
        return summary
    except Exception as error:
        await repository.rollback()
        run.status = TrainingStatus.FAILED
        run.error_message = str(error)[:2000]
        await repository.commit()
        raise

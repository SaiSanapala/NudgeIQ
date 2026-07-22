"""Point-in-time ranking dataset construction from persisted TRAIN and validation splits."""

import json
import os
import time
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from nudgeiq.models.data import SplitName
from nudgeiq.models.recommendation import RankingDatasetVersion, TrainingStatus
from nudgeiq.ranking.artifacts import ranking_dataset_version_id, save_ranking_dataset
from nudgeiq.ranking.features import ranking_features
from nudgeiq.ranking.labels import future_labels, label_window_end
from nudgeiq.ranking.registry import FEATURE_ORDER, FEATURE_SET_VERSION
from nudgeiq.ranking.schemas import RankingDataset, RankingDatasetConfiguration, RankingRow
from nudgeiq.ranking.validation import validate_ranking_dataset
from nudgeiq.recommendation.schemas import TrainingEvent
from nudgeiq.recommendation.service import ModelKind, build_model
from nudgeiq.repositories.data import DataRepository
from nudgeiq.repositories.recommendation import RecommendationRepository
from nudgeiq.retrieval.analysis import popularity_bands
from nudgeiq.retrieval.generator import CandidateGenerator
from nudgeiq.retrieval.service import load_generator


def temporal_training_cutoff(events: list[TrainingEvent], fraction: float) -> datetime:
    """Select a timestamp boundary without putting tied timestamps on both sides."""
    timestamps = sorted({event.timestamp for event in events})
    if len(timestamps) < 2:
        raise ValueError("TRAIN requires at least two distinct timestamps for ranker supervision")
    index = min(len(timestamps) - 2, max(0, int(len(timestamps) * fraction) - 1))
    selected: datetime = timestamps[index]
    return selected


def _query_id(split_name: str, user_id: str, cutoff: datetime) -> str:
    value = f"{split_name}|{user_id}|{cutoff.isoformat()}"
    return "query-" + sha256(value.encode()).hexdigest()[:20]


def _build_rows(
    *,
    split_name: str,
    users: set[str],
    generator: CandidateGenerator,
    history: list[TrainingEvent],
    label_events: list[TrainingEvent],
    cutoff: datetime,
    window_end: datetime,
    configuration: RankingDatasetConfiguration,
) -> tuple[list[RankingRow], dict[str, int]]:
    labels = future_labels(label_events, cutoff, window_end, configuration.relevance_mode)
    bands = popularity_bands(dict(Counter(event.item_id for event in history)))
    rows: list[RankingRow] = []
    counters: Counter[str] = Counter()
    for (user_id, item_id), grade in labels.items():
        if user_id in users and grade > 0:
            counters[f"future_positive_band:{bands.get(item_id, 'long_tail')}"] += 1
    for user_id in sorted(users):
        query_id = _query_id(split_name, user_id, cutoff)
        summary = generator.generate(
            user_id, configuration.candidate_limit, configuration.eligibility, query_id
        )
        if not summary.candidates:
            counters["groups_without_candidates"] += 1
            continue
        positive_candidates = 0
        for candidate in summary.candidates:
            label = labels.get((user_id, candidate.item_id), 0)
            positive_candidates += int(label > 0)
            if label > 0:
                counters[
                    f"recovered_positive_band:{bands.get(candidate.item_id, 'long_tail')}"
                ] += 1
            rows.append(
                RankingRow(
                    query_id=query_id,
                    user_id=user_id,
                    item_id=candidate.item_id,
                    split_name=split_name,  # type: ignore[arg-type]
                    prediction_timestamp=cutoff,
                    label_window_start=cutoff,
                    label_window_end=window_end,
                    label=label,
                    features=ranking_features(history, candidate, cutoff),
                    retrieval_sources=candidate.retrieval_sources,
                    source_model_versions=candidate.model_versions,
                )
            )
        counters["groups"] += 1
        counters[
            "groups_with_positive_candidate"
            if positive_candidates
            else "groups_without_positive_candidate"
        ] += 1
        counters["positive_rows"] += positive_candidates
    counters["rows"] = len(rows)
    counters["future_positive_items"] = sum(grade > 0 for grade in labels.values())
    return rows, dict(counters)


async def _historical_generator(
    repository: RecommendationRepository,
    source_versions: dict[str, str],
    budgets: dict[str, int],
    dataset_version_id: str,
    history: list[TrainingEvent],
    active_items: set[str],
    cutoff: datetime,
) -> CandidateGenerator:
    models: dict[str, Any] = {}
    historical_versions: dict[str, str] = {}
    for source, version in sorted(source_versions.items()):
        record = await repository.get_model(version)
        if record is None or record.dataset_version_id != dataset_version_id:
            raise ValueError("ranking retrieval sources cannot mix dataset versions")
        configuration = record.configuration.get("model", {})
        if record.model_name not in {
            "popularity",
            "category_popularity",
            "item_cf",
            "matrix_factorization",
        }:
            raise ValueError(f"unsupported retrieval source model: {record.model_name}")
        kind: ModelKind = record.model_name  # type: ignore[assignment]
        model = build_model(kind, configuration).fit(history, active_items, cutoff)
        prefix = sha256(
            json.dumps(
                {"source_model": version, "cutoff": cutoff.isoformat()}, sort_keys=True
            ).encode()
        ).hexdigest()[:12]
        model.model_version = f"{version}@train-prefix-{prefix}"
        models[source] = model
        historical_versions[source] = model.model_version
    return CandidateGenerator(models, historical_versions, dataset_version_id, budgets)


async def build_persisted_ranking_dataset(
    repository: RecommendationRepository,
    *,
    dataset_version_id: str,
    retrieval_configuration_id: str,
    configuration: RankingDatasetConfiguration,
    artifact_root: Path,
) -> RankingDatasetVersion:
    """Build exact-prefix TRAIN groups and full-TRAIN validation groups; test is never read."""
    configuration.validate()
    began = time.perf_counter()
    dataset_metadata = await DataRepository(repository.session).get_dataset(dataset_version_id)
    if dataset_metadata is None:
        raise ValueError(f"dataset version is not registered: {dataset_version_id}")
    result_label = (
        "synthetic fixture results are functional verification only"
        if dataset_metadata.configuration.get("synthetic_fixture") is True
        else "real dataset execution; measured values only"
    )
    retrieval_record, validation_generator = await load_generator(
        repository, retrieval_configuration_id
    )
    if retrieval_record.dataset_version_id != dataset_version_id:
        raise ValueError("ranking dataset and retrieval configuration versions cannot be mixed")
    configured_eligibility = retrieval_record.configuration["eligibility"]
    if configured_eligibility != configuration.as_dict()["eligibility"]:
        raise ValueError("ranking eligibility must match the selected retrieval configuration")
    code_version = os.getenv("NUDGEIQ_CODE_VERSION", "unknown")
    identity_configuration = configuration.as_dict() | {
        "schema_version": "ranking-dataset-v1",
        "code_version": code_version,
    }
    version = ranking_dataset_version_id(
        dataset_version_id,
        retrieval_configuration_id,
        FEATURE_SET_VERSION,
        identity_configuration,
    )
    existing = await repository.get_ranking_dataset(version)
    if existing is not None:
        if existing.status is TrainingStatus.COMPLETED:
            return existing
        raise FileExistsError(
            f"ranking dataset run already exists with {existing.status}: {version}"
        )
    record = RankingDatasetVersion(
        ranking_dataset_version_id=version,
        dataset_version_id=dataset_version_id,
        retrieval_configuration_id=retrieval_configuration_id,
        feature_set_version=FEATURE_SET_VERSION,
        artifact_path=None,
        artifact_checksum=None,
        configuration=identity_configuration,
        summary={},
        status=TrainingStatus.PENDING,
    )
    await repository.create_ranking_dataset(record)
    await repository.commit()
    destination = artifact_root / version
    try:
        record.status = TrainingStatus.RUNNING
        await repository.commit()
        train = await repository.load_training_data(dataset_version_id)
        validation = await repository.load_split(dataset_version_id, SplitName.VALIDATION)
        cutoff = temporal_training_cutoff(train.events, configuration.train_history_fraction)
        prefix = [event for event in train.events if event.timestamp <= cutoff]
        suffix = [event for event in train.events if event.timestamp > cutoff]
        if not prefix or not suffix:
            raise ValueError("TRAIN temporal subdivision produced an empty history or label window")
        historical_generator = await _historical_generator(
            repository,
            retrieval_record.source_model_versions,
            retrieval_record.configuration["budgets"],
            dataset_version_id,
            prefix,
            train.active_items,
            cutoff,
        )
        train_end = label_window_end(
            cutoff, train.maximum_timestamp, configuration.label_horizon_hours
        )
        validation_end = label_window_end(
            train.maximum_timestamp,
            validation.maximum_timestamp,
            configuration.label_horizon_hours,
        )
        train_rows, train_summary = _build_rows(
            split_name="train",
            users={event.user_id for event in suffix},
            generator=historical_generator,
            history=prefix,
            label_events=suffix,
            cutoff=cutoff,
            window_end=train_end,
            configuration=configuration,
        )
        validation_rows, validation_summary = _build_rows(
            split_name="validation",
            users={event.user_id for event in validation.events},
            generator=validation_generator,
            history=train.events,
            label_events=validation.events,
            cutoff=train.maximum_timestamp,
            window_end=validation_end,
            configuration=configuration,
        )
        rows = tuple(
            sorted(
                train_rows + validation_rows,
                key=lambda row: (row.split_name, row.query_id, row.item_id),
            )
        )
        dataset = RankingDataset(
            dataset_version_id,
            retrieval_configuration_id,
            FEATURE_SET_VERSION,
            FEATURE_ORDER,
            rows,
            configuration,
        )
        counts = validate_ranking_dataset(dataset)
        label_distribution = dict(Counter(str(row.label) for row in rows))
        summary: dict[str, Any] = {
            "label": result_label,
            "schema_version": "ranking-dataset-v1",
            "code_version": code_version,
            "temporal_design": (
                "global TRAIN prefix for retrieval/features; later TRAIN labels; "
                "persisted validation labels; test untouched"
            ),
            "training_feature_cutoff": cutoff.isoformat(),
            "training_label_window": [cutoff.isoformat(), train_end.isoformat()],
            "validation_feature_cutoff": train.maximum_timestamp.isoformat(),
            "validation_label_window": [
                train.maximum_timestamp.isoformat(),
                validation_end.isoformat(),
            ],
            "counts": counts,
            "train": train_summary,
            "validation": validation_summary,
            "label_distribution": label_distribution,
            "positive_label_rate": sum(row.label > 0 for row in rows) / len(rows),
            "dataset_construction_seconds": time.perf_counter() - began,
        }
        manifest = save_ranking_dataset(dataset, destination, summary)
        record.artifact_path = str(destination)
        record.artifact_checksum = manifest["manifest_checksum"]
        record.summary = summary
        record.status = TrainingStatus.COMPLETED
        await repository.commit()
        return record
    except Exception as error:
        await repository.rollback()
        record.status = TrainingStatus.FAILED
        record.error_message = str(error)[:2000]
        await repository.commit()
        raise

"""Typed ranking configuration and row records."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from nudgeiq.recommendation.schemas import EligibilityPolicy

RankingSplit = Literal["train", "validation"]
RelevanceMode = Literal["purchase", "engagement"]


@dataclass(frozen=True)
class RankingDatasetConfiguration:
    """Explicit time, label, retrieval, and eligibility policy for a ranking dataset."""

    train_history_fraction: float = 0.7
    candidate_limit: int = 200
    relevance_mode: RelevanceMode = "engagement"
    label_horizon_hours: int | None = None
    eligibility: EligibilityPolicy = field(default_factory=EligibilityPolicy)
    random_seed: int = 42

    def validate(self) -> None:
        if not 0.0 < self.train_history_fraction < 1.0:
            raise ValueError("train_history_fraction must be between zero and one")
        if self.candidate_limit <= 0 or self.candidate_limit > 1000:
            raise ValueError("candidate_limit must be between 1 and 1000")
        if self.label_horizon_hours is not None and self.label_horizon_hours <= 0:
            raise ValueError("label_horizon_hours must be positive")

    def as_dict(self) -> dict[str, Any]:
        return {
            "train_history_fraction": self.train_history_fraction,
            "candidate_limit": self.candidate_limit,
            "relevance_mode": self.relevance_mode,
            "label_horizon_hours": self.label_horizon_hours,
            "eligibility": {
                "exclude_inactive": self.eligibility.exclude_inactive,
                "exclude_purchased": self.eligibility.exclude_purchased,
                "exclude_all_interacted": self.eligibility.exclude_all_interacted,
                "exclusions": sorted(self.eligibility.exclusions),
            },
            "random_seed": self.random_seed,
        }


@dataclass(frozen=True)
class RankingRow:
    query_id: str
    user_id: str
    item_id: str
    split_name: RankingSplit
    prediction_timestamp: datetime
    label_window_start: datetime
    label_window_end: datetime
    label: int
    features: dict[str, float]
    retrieval_sources: tuple[str, ...]
    source_model_versions: dict[str, str]

    def as_record(self, feature_order: tuple[str, ...]) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "user_id": self.user_id,
            "item_id": self.item_id,
            "split_name": self.split_name,
            "prediction_timestamp": self.prediction_timestamp,
            "label_window_start": self.label_window_start,
            "label_window_end": self.label_window_end,
            "label": self.label,
            "retrieval_sources": list(self.retrieval_sources),
            "source_model_versions": self.source_model_versions,
            **{name: self.features[name] for name in feature_order},
        }


@dataclass(frozen=True)
class RankingDataset:
    dataset_version_id: str
    retrieval_configuration_id: str
    feature_set_version: str
    feature_order: tuple[str, ...]
    rows: tuple[RankingRow, ...]
    configuration: RankingDatasetConfiguration

    def rows_for(self, split_name: RankingSplit) -> list[RankingRow]:
        return [row for row in self.rows if row.split_name == split_name]

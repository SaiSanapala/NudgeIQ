"""Canonical, provenance-preserving candidate records."""

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class Candidate:
    user_id: str
    item_id: str
    retrieval_sources: tuple[str, ...]
    source_scores: dict[str, float]
    source_ranks: dict[str, int]
    normalized_source_scores: dict[str, float]
    number_of_sources: int
    maximum_source_score: float
    minimum_source_rank: int
    generated_at: datetime
    model_versions: dict[str, str]
    dataset_version_id: str
    source_retrieval_types: dict[str, str] = field(default_factory=dict)
    eligibility_status: str = "eligible"
    exclusion_reason: str | None = None
    request_context_id: str | None = None


@dataclass(frozen=True)
class CandidateSummary:
    candidates: list[Candidate]
    source_counts: dict[str, int] = field(default_factory=dict)

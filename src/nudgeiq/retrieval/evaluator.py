"""Leakage-safe candidate recall evaluation against one persisted future split."""

from collections import defaultdict
from pathlib import Path
from typing import Any

from nudgeiq.models.data import SplitName
from nudgeiq.recommendation.evaluator import relevant_event_types
from nudgeiq.recommendation.schemas import EligibilityPolicy, TrainingEvent
from nudgeiq.retrieval.generator import CandidateGenerator
from nudgeiq.retrieval.metrics import candidate_count_summary, candidate_hit_rate, candidate_recall


def evaluate_candidates(
    generator: CandidateGenerator,
    train: list[TrainingEvent],
    future: list[TrainingEvent],
    policy: EligibilityPolicy,
    *,
    relevance_mode: str = "purchase",
    ks: tuple[int, ...] = (50, 100, 200),
) -> dict[str, Any]:
    """Generate from training-only sources, then compare pools to later labels."""
    if not train or not future:
        raise ValueError("training and future events must not be empty")
    if any(event.split_name is not SplitName.TRAIN for event in train):
        raise ValueError("candidate generation training input contains a non-training split")
    if {event.split_name for event in future} not in ({SplitName.VALIDATION}, {SplitName.TEST}):
        raise ValueError("candidate evaluation requires one validation or test split")
    if max(event.timestamp for event in train) >= min(event.timestamp for event in future):
        raise ValueError("future candidate labels are not strictly after training")
    positives: dict[str, set[str]] = defaultdict(set)
    relevant_types = relevant_event_types(relevance_mode)
    for event in future:
        if event.event_type in relevant_types:
            positives[event.user_id].add(event.item_id)
    max_k = max(ks)
    pools: list[tuple[set[str], set[str]]] = []
    source_candidates: defaultdict[str, set[str]] = defaultdict(set)
    source_relevant: defaultdict[str, set[str]] = defaultdict(set)
    counts: list[int] = []
    for user_id in sorted(positives):
        summary = generator.generate(user_id, max_k, policy, context_id=f"evaluation:{user_id}")
        pool = {candidate.item_id for candidate in summary.candidates}
        if not pool:
            continue
        relevant = positives[user_id]
        pools.append((pool, relevant))
        counts.append(len(pool))
        for candidate in summary.candidates:
            for source in candidate.retrieval_sources:
                source_candidates[source].add(candidate.item_id)
                if candidate.item_id in relevant:
                    source_relevant[source].add(candidate.item_id)
    metrics: dict[str, float] = {}
    for k in ks:
        truncated = [
            ({item.item_id for item in generator.generate(user, k, policy).candidates}, relevant)
            for user, relevant in sorted(positives.items())
        ]
        usable = [(pool, relevant) for pool, relevant in truncated if pool]
        metrics[f"candidate_recall@{k}"] = (
            sum(candidate_recall(pool, relevant) for pool, relevant in usable) / len(usable)
            if usable
            else 0.0
        )
        metrics[f"candidate_hit_rate@{k}"] = (
            sum(candidate_hit_rate(pool, relevant) for pool, relevant in usable) / len(usable)
            if usable
            else 0.0
        )
    source_contribution = {
        source: {
            "unique_candidates": len(items),
            "relevant_items_recovered": len(source_relevant[source]),
        }
        for source, items in source_candidates.items()
    }
    return {
        "sample_size": len(pools),
        "relevance_mode": relevance_mode,
        "ks": list(ks),
        "metrics": metrics,
        "candidate_count": candidate_count_summary(counts, max_k),
        "source_contribution": source_contribution,
        "note": "Candidate recall measures pool retrieval, not final ranked recommendation recall.",
    }


def write_evaluation_report(artifact_directory: str | Path, report: dict[str, Any]) -> Path:
    import json

    path = Path(artifact_directory) / "metrics.json"
    path.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    return path

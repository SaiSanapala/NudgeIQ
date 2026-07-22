"""Same-pool two-stage ranking evaluation and diagnostics."""

from collections import defaultdict
from collections.abc import Callable
from math import log2

import numpy as np
from numpy.typing import NDArray

from nudgeiq.ranking.schemas import RankingRow
from nudgeiq.recommendation.metrics import (
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def _grouped(rows: list[RankingRow]) -> dict[str, list[RankingRow]]:
    result: dict[str, list[RankingRow]] = defaultdict(list)
    for row in rows:
        result[row.query_id].append(row)
    return dict(result)


def oracle_upper_bound(rows: list[RankingRow], k: int) -> float:
    groups = _grouped(rows)
    return (
        sum(
            ndcg_at_k(
                [row.item_id for row in sorted(group, key=lambda row: (-row.label, row.item_id))],
                {row.item_id for row in group if row.label > 0},
                k,
            )
            for group in groups.values()
        )
        / len(groups)
        if groups
        else 0.0
    )


def graded_ndcg(rows: list[RankingRow], k: int) -> float:
    """NDCG using the configured relevance grades, manually testable per group."""
    gains = [(2**row.label - 1) / log2(rank + 2) for rank, row in enumerate(rows[:k])]
    ideal_labels = sorted((row.label for row in rows), reverse=True)[:k]
    ideal = sum((2**label - 1) / log2(rank + 2) for rank, label in enumerate(ideal_labels))
    return sum(gains) / ideal if ideal else 0.0


def _metrics_for_order(
    rows: list[RankingRow], order: Callable[[RankingRow], tuple[float, ...]], ks: tuple[int, ...]
) -> dict[str, float]:
    groups = _grouped(rows)
    catalog = {row.item_id for row in rows}
    item_counts = {row.item_id: row.features["item_interaction_count"] for row in rows}
    output: dict[str, float] = {}
    for k in ks:
        values: defaultdict[str, float] = defaultdict(float)
        exposed: set[str] = set()
        popularity = novelty = 0.0
        for group in groups.values():
            ranked = sorted(group, key=lambda row: (order(row), row.item_id))
            recommendations = [row.item_id for row in ranked[:k]]
            relevant = {row.item_id for row in group if row.label > 0}
            values["precision"] += precision_at_k(recommendations, relevant, k)
            values["recall"] += recall_at_k(recommendations, relevant, k)
            values["ndcg"] += graded_ndcg(ranked, k)
            values["hit_rate"] += hit_rate_at_k(recommendations, relevant, k)
            values["mrr"] += reciprocal_rank(recommendations, relevant)
            exposed.update(recommendations)
            for item in recommendations:
                share = item_counts.get(item, 0.0) / max(1.0, sum(item_counts.values()))
                popularity += item_counts.get(item, 0.0)
                novelty += -log2(max(share, 1.0 / max(1, len(catalog))))
        denominator = max(1, len(groups))
        exposure_count = sum(min(k, len(group)) for group in groups.values())
        for name in ("precision", "recall", "ndcg", "hit_rate", "mrr"):
            output[f"{name}@{k}" if name != "mrr" else f"mrr@{k}"] = values[name] / denominator
        output[f"catalog_coverage@{k}"] = len(exposed) / max(1, len(catalog))
        output[f"user_coverage@{k}"] = (
            sum(len(group) >= k for group in groups.values()) / denominator
        )
        output[f"average_recommendation_popularity@{k}"] = popularity / max(1, exposure_count)
        output[f"novelty@{k}"] = novelty / max(1, exposure_count)
    return output


def evaluate_rankings(
    rows: list[RankingRow],
    predictions: NDArray[np.float64],
    ks: tuple[int, ...] = (5, 10, 20),
    low_history_threshold: int = 5,
) -> dict[str, object]:
    if len(rows) != len(predictions):
        raise ValueError("prediction count must equal ranking row count")
    scored = {id(row): float(score) for row, score in zip(rows, predictions, strict=True)}
    baselines: dict[str, Callable[[RankingRow], tuple[float, ...]]] = {
        "lambdamart": lambda row: (-scored[id(row)],),
        "raw_candidate_order": lambda row: (
            -row.features["reciprocal_rank_aggregate"],
            row.features["best_source_rank"],
        ),
        "reciprocal_rank": lambda row: (-row.features["reciprocal_rank_aggregate"],),
    }
    unavailable_baselines: dict[str, str] = {}
    for source, name in (
        ("als", "als_only"),
        ("item_cf", "item_cf_only"),
        ("popularity", "popularity_only"),
        ("category", "category_only"),
    ):
        if any(row.features[f"retrieved_by_{source}"] for row in rows):

            def source_order(row: RankingRow, source_name: str = source) -> tuple[float, ...]:
                return (row.features[f"{source_name}_rank"] or 1e9,)

            baselines[name] = source_order
        else:
            unavailable_baselines[name] = (
                f"source {source} is absent from the selected retrieval configuration"
            )
    comparisons = {name: _metrics_for_order(rows, order, ks) for name, order in baselines.items()}
    groups = _grouped(rows)
    histories = {
        query: group[0].features["user_interaction_count"] for query, group in groups.items()
    }
    segments = {
        "cold": {query for query, count in histories.items() if count == 0},
        "low_history": {
            query for query, count in histories.items() if 0 < count < low_history_threshold
        },
        "warm": {query for query, count in histories.items() if count >= low_history_threshold},
    }
    segment_metrics = {
        name: {
            "sample_size": len(queries),
            "metrics": _metrics_for_order(
                [row for row in rows if row.query_id in queries], baselines["lambdamart"], ks
            )
            if queries
            else {},
        }
        for name, queries in segments.items()
    }
    band_names = {0: "long_tail", 1: "mid_tail", 2: "head"}
    bands = {row.item_id: band_names[int(row.features["item_popularity_band"])] for row in rows}
    long_tail: dict[str, object] = {}
    learned_scores = {id(row): float(score) for row, score in zip(rows, predictions, strict=True)}
    learned_ranked = {
        query: sorted(group, key=lambda row: (-learned_scores[id(row)], row.item_id))
        for query, group in groups.items()
    }
    for band in ("head", "mid_tail", "long_tail"):
        band_rows = [row for row in rows if bands.get(row.item_id) == band]
        queries_with_positives = {
            query
            for query, group in groups.items()
            if any(row.label > 0 and bands.get(row.item_id) == band for row in group)
        }
        relevant_count = sum(row.label > 0 and bands.get(row.item_id) == band for row in rows)
        recovered = sum(
            row.label > 0 and bands.get(row.item_id) == band
            for query in queries_with_positives
            for row in learned_ranked[query][:20]
        )
        exposures = sum(
            bands.get(row.item_id) == band
            for group in learned_ranked.values()
            for row in group[:20]
        )
        total_exposures = sum(min(20, len(group)) for group in learned_ranked.values())
        long_tail[band] = {
            "positive_sample_size": relevant_count,
            "candidate_sample_size": len(band_rows),
            "group_sample_size": len(queries_with_positives),
            "ranking_recall_among_retrieved@20": (
                recovered / relevant_count if relevant_count else 0.0
            ),
            "exposure_share@20": exposures / total_exposures if total_exposures else 0.0,
        }
    groups_without_positive = sum(
        not any(row.label > 0 for row in group) for group in groups.values()
    )
    return {
        "comparisons": comparisons,
        "unavailable_baselines": unavailable_baselines,
        "segments": segment_metrics,
        "long_tail": long_tail,
        "oracle_ndcg": {str(k): oracle_upper_bound(rows, k) for k in ks},
        "groups": len(groups),
        "groups_without_positive_candidate": groups_without_positive,
        "groups_with_fewer_than_k": {
            str(k): sum(len(group) < k for group in groups.values()) for k in ks
        },
        "diversity": {
            "status": "unavailable",
            "reason": "ranking artifact has no reliable item-category column",
        },
        "category_segments": {
            "status": "unavailable",
            "reason": "reliable candidate category metadata is unavailable",
        },
        "feature_effects": {
            "status": "unavailable",
            "reason": (
                "tree feature importance is not a signed or causal effect; "
                "SHAP is not a core dependency"
            ),
        },
        "score_distribution": {
            "minimum": float(np.min(predictions)) if len(predictions) else 0.0,
            "maximum": float(np.max(predictions)) if len(predictions) else 0.0,
            "mean": float(np.mean(predictions)) if len(predictions) else 0.0,
        },
        "feature_missingness": {
            name: sum(not np.isfinite(row.features[name]) for row in rows) / max(1, len(rows))
            for name in rows[0].features
        }
        if rows
        else {},
        "feature_distributions": {
            name: {
                "minimum": min(row.features[name] for row in rows),
                "maximum": max(row.features[name] for row in rows),
                "mean": sum(row.features[name] for row in rows) / len(rows),
            }
            for name in rows[0].features
        }
        if rows
        else {},
    }

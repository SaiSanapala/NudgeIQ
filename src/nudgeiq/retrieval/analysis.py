"""Pure, manually testable retrieval analysis helpers built from training-period facts."""

from collections import Counter, defaultdict

from nudgeiq.models.data import SplitName
from nudgeiq.recommendation.evaluator import relevant_event_types, user_segments
from nudgeiq.recommendation.schemas import EligibilityPolicy, TrainingEvent
from nudgeiq.retrieval.generator import CandidateGenerator
from nudgeiq.retrieval.metrics import candidate_hit_rate, candidate_recall


def ablation_combinations(source_names: set[str]) -> dict[str, list[str]]:
    """Return required single, combined, all-source, and leave-one-out source sets."""
    names = sorted(source_names)
    combinations = {f"{name}_only": [name] for name in names}
    if {"als", "item_cf"} <= source_names:
        combinations["als_plus_item_cf"] = ["als", "item_cf"]
    if {"als", "category"} <= source_names:
        combinations["als_plus_category"] = ["als", "category"]
    if {"als", "item_cf", "category"} <= source_names:
        combinations["als_plus_item_cf_plus_category"] = ["als", "item_cf", "category"]
    combinations["all_sources"] = names
    if len(names) > 1:
        combinations.update(
            {f"all_except_{name}": [other for other in names if other != name] for name in names}
        )
    return combinations


def popularity_bands(training_item_counts: dict[str, int]) -> dict[str, str]:
    """Head first 20%, mid next 30%, long-tail remainder of cumulative TRAIN volume."""
    if not training_item_counts or sum(training_item_counts.values()) <= 0:
        return {}
    total = sum(training_item_counts.values())
    running = 0
    bands: dict[str, str] = {}
    for item, count in sorted(training_item_counts.items(), key=lambda pair: (-pair[1], pair[0])):
        prior = running / total
        bands[item] = "head" if prior < 0.2 else "mid_tail" if prior < 0.5 else "long_tail"
        running += count
    return bands


def jaccard(left: set[str], right: set[str]) -> float:
    return len(left & right) / len(left | right) if left or right else 0.0


def source_overlap(
    source_candidates: dict[str, dict[str, set[str]]],
) -> dict[str, dict[str, float]]:
    """Mean per-user Jaccard, preventing high-volume users from dominating overlap."""
    names = sorted(source_candidates)
    users = sorted({user for values in source_candidates.values() for user in values})
    return {
        left: {
            right: (
                sum(
                    jaccard(
                        source_candidates[left].get(user, set()),
                        source_candidates[right].get(user, set()),
                    )
                    for user in users
                )
                / len(users)
                if users
                else 0.0
            )
            for right in names
        }
        for left in names
    }


def unique_source_items(
    source_candidates: dict[str, set[tuple[str, str]]],
) -> dict[str, set[tuple[str, str]]]:
    return {
        name: values
        - set().union(
            *(other for other_name, other in source_candidates.items() if other_name != name)
        )
        for name, values in source_candidates.items()
    }


def band_recall(
    relevant: dict[str, set[str]], candidates: dict[str, set[str]], bands: dict[str, str]
) -> dict[str, dict[str, float | int]]:
    result: dict[str, dict[str, float | int]] = {}
    for band in ("head", "mid_tail", "long_tail"):
        outcomes = [
            (
                items & {item for item, item_band in bands.items() if item_band == band},
                candidates.get(user, set()),
            )
            for user, items in relevant.items()
        ]
        eligible = [(items, pool) for items, pool in outcomes if items]
        result[band] = {
            "sample_size": len(eligible),
            "recall": sum(len(items & pool) / len(items) for items, pool in eligible)
            / len(eligible)
            if eligible
            else 0.0,
        }
    return result


def evaluate_ablation(
    sources: dict[str, object],
    versions: dict[str, str],
    budgets: dict[str, int],
    train: list[TrainingEvent],
    future: list[TrainingEvent],
    policy: EligibilityPolicy,
    *,
    ks: tuple[int, ...] = (50, 100, 200),
) -> dict[str, object]:
    """Evaluate one source set and retain source-level output for aggregate comparisons."""
    if not train or not future or any(event.split_name is not SplitName.TRAIN for event in train):
        raise ValueError("ablation requires persisted training events only")
    if {event.split_name for event in future} != {SplitName.VALIDATION}:
        raise ValueError("ablation selection is validation-only")
    positives: dict[str, set[str]] = defaultdict(set)
    for event in future:
        if event.event_type in relevant_event_types("purchase"):
            positives[event.user_id].add(event.item_id)
    generator = CandidateGenerator(sources, versions, "analysis", budgets)
    max_k = max(ks)
    pools: dict[str, set[str]] = {}
    source_rows: dict[str, dict[str, set[str]]] = {name: defaultdict(set) for name in sources}
    source_pairs: dict[str, set[tuple[str, str]]] = {name: set() for name in sources}
    source_fallbacks: Counter[str] = Counter()
    source_outputs: Counter[str] = Counter()
    for user in sorted(positives):
        summary = generator.generate(user, max_k, policy)
        pools[user] = {candidate.item_id for candidate in summary.candidates}
        for candidate in summary.candidates:
            for source in candidate.retrieval_sources:
                source_rows[source][user].add(candidate.item_id)
                source_pairs[source].add((user, candidate.item_id))
                source_outputs[source] += 1
                if candidate.source_retrieval_types.get(source) == "global_popularity_fallback":
                    source_fallbacks[source] += 1
    metrics: dict[str, float] = {}
    for k in ks:
        truncated = {
            user: {
                candidate.item_id for candidate in generator.generate(user, k, policy).candidates
            }
            for user in positives
        }
        metrics[f"candidate_recall@{k}"] = (
            sum(candidate_recall(truncated[user], labels) for user, labels in positives.items())
            / len(positives)
            if positives
            else 0.0
        )
        metrics[f"candidate_hit_rate@{k}"] = (
            sum(candidate_hit_rate(truncated[user], labels) for user, labels in positives.items())
            / len(positives)
            if positives
            else 0.0
        )
    counts = [len(pool) for pool in pools.values()]
    catalog = set().union(*pools.values()) if pools else set()
    training_counts = Counter(event.item_id for event in train)
    bands = popularity_bands(dict(training_counts))
    exposure = Counter(bands.get(item, "unknown") for pool in pools.values() for item in pool)
    total_exposure = sum(exposure.values())
    segments = user_segments(train, future, 5)
    segment_results = {}
    for segment, events in segments.items():
        users = {event.user_id for event in events if event.user_id in positives}
        segment_results[segment] = {
            "sample_size": len(users),
            "candidate_recall@100": sum(
                candidate_recall(pools.get(user, set()), positives[user]) for user in users
            )
            / len(users)
            if users
            else 0.0,
            "user_coverage": sum(bool(pools.get(user)) for user in users) / len(users)
            if users
            else 0.0,
        }
    return {
        "metrics": metrics,
        "sample_size": len(positives),
        "user_coverage": sum(bool(pool) for pool in pools.values()) / len(positives)
        if positives
        else 0.0,
        "catalog_coverage": len(catalog) / len(training_counts) if training_counts else 0.0,
        "average_candidate_count": sum(counts) / len(counts) if counts else 0.0,
        "median_candidate_count": sorted(counts)[len(counts) // 2] if counts else 0,
        "full_budget_rate": sum(value >= max_k for value in counts) / len(counts)
        if counts
        else 0.0,
        "effective_cutoff": min(max_k, len(training_counts)),
        "cutoff_status": {
            str(k): {
                "requested_cutoff": k,
                "effective_cutoff": min(k, len(training_counts)),
                "eligible_catalog_size": len(training_counts),
                "saturated": len(training_counts) < k,
            }
            for k in ks
        },
        "eligible_catalog_size": len(training_counts),
        "saturated": len(training_counts) < max_k,
        "source_overlap": source_overlap(source_rows),
        "unique_source_candidates": {
            name: len(values) for name, values in unique_source_items(source_pairs).items()
        },
        "source_contribution": {
            name: {
                "users_served": len(rows),
                "total_candidates": sum(len(items) for items in rows.values()),
                "unique_user_item_candidates": len(source_pairs[name]),
                "relevant_items_recovered": sum(
                    len(items & positives[user]) for user, items in rows.items()
                ),
                "unique_candidates_not_from_others": len(unique_source_items(source_pairs)[name]),
                "fallback_rate": source_fallbacks[name] / source_outputs[name]
                if source_outputs[name]
                else 0.0,
            }
            for name, rows in source_rows.items()
        },
        "long_tail": band_recall(positives, pools, bands),
        "exposure_share_by_band": {
            band: count / total_exposure if total_exposure else 0.0
            for band, count in exposure.items()
        },
        "segments": segment_results,
    }

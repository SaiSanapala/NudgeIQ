"""First-class delayed, provenance, integrity, policy, and long-tail metrics."""

from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import median
from typing import Any

from nudgeiq.experiments.analysis import sample_ratio_mismatch
from nudgeiq.monitoring.schemas import MetricResult
from nudgeiq.recommendation.artifacts import sha256_file
from nudgeiq.recommendation.metrics import (
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from nudgeiq.retrieval.analysis import popularity_bands, source_overlap, unique_source_items


def _metric(
    name: str,
    value: float | None,
    sample_size: int,
    *,
    status: str = "healthy",
    severity: str = "info",
    metadata: dict[str, Any] | None = None,
) -> MetricResult:
    return MetricResult(
        name, value, status, severity, sample_size=sample_size, metadata=metadata or {}
    )


def _attributed_events(
    data: dict[str, Any], configuration: dict[str, Any]
) -> list[tuple[Any, str]]:
    """Return only linked outcomes occurring after display and inside the declared window."""
    relevant = {"click", "add_to_cart", "purchase"}
    window = timedelta(seconds=int(configuration.get("attribution_window_seconds", 604_800)))
    impressions = {item.impression_id: item for item in data["impressions"]}
    request_items = {
        (item.recommendation_request_id, item.item_id): item for item in data["impressions"]
    }
    attributed: list[tuple[Any, str]] = []
    for event in data["events"]:
        impression = impressions.get(event.impression_id) or request_items.get(
            (event.recommendation_request_id, event.item_id)
        )
        if (
            impression
            and event.item_id
            and event.event_type in relevant
            and impression.displayed_at <= event.event_timestamp <= impression.displayed_at + window
        ):
            attributed.append((event, impression.recommendation_request_id))
    return attributed


def _outcomes(data: dict[str, Any], configuration: dict[str, Any]) -> dict[str, set[str]]:
    outcomes: dict[str, set[str]] = defaultdict(set)
    for event, request_id in _attributed_events(data, configuration):
        outcomes[request_id].add(event.item_id)
    return outcomes


def delayed_quality_metrics(
    data: dict[str, Any], configuration: dict[str, Any]
) -> list[MetricResult]:
    """Calculate delayed ranking quality from persisted impressions and later linked outcomes."""
    ks = tuple(int(value) for value in configuration.get("k_values", [5, 10, 20]))
    by_request: dict[str, list[Any]] = defaultdict(list)
    for impression in data["impressions"]:
        by_request[impression.recommendation_request_id].append(impression)
    outcomes = _outcomes(data, configuration)
    groups = sorted(by_request)
    results: list[MetricResult] = []
    for k in ks:
        values: dict[str, list[float]] = {
            name: [] for name in ("precision", "recall", "ndcg", "hit_rate")
        }
        for request_id in groups:
            ranked = [
                row.item_id for row in sorted(by_request[request_id], key=lambda row: row.rank)
            ]
            relevant = outcomes.get(request_id, set())
            values["precision"].append(precision_at_k(ranked, relevant, k))
            values["recall"].append(recall_at_k(ranked, relevant, k))
            values["ndcg"].append(ndcg_at_k(ranked, relevant, k))
            values["hit_rate"].append(hit_rate_at_k(ranked, relevant, k))
        for name, samples in values.items():
            results.append(
                _metric(
                    f"delayed_quality.{name}@{k}",
                    sum(samples) / len(samples) if samples else None,
                    len(samples),
                    status="healthy" if samples else "insufficient_data",
                    metadata={"data_source": configuration.get("data_source", "live")},
                )
            )
        recall = next(item for item in results if item.name == f"delayed_quality.recall@{k}")
        results.append(
            _metric(
                f"delayed_quality.final_ranking_recall@{k}",
                recall.value,
                recall.sample_size,
                status=recall.status,
                metadata={"data_source": configuration.get("data_source", "live")},
            )
        )
    reciprocal = []
    relevant_ranks: dict[str, list[int]] = {"click": [], "purchase": []}
    for request_id in groups:
        ordered = sorted(by_request[request_id], key=lambda row: row.rank)
        reciprocal.append(
            reciprocal_rank([row.item_id for row in ordered], outcomes.get(request_id, set()))
        )
    for event, request_id in _attributed_events(data, configuration):
        if event.event_type not in relevant_ranks or not event.item_id:
            continue
        match = next(
            (
                row.rank
                for row in by_request.get(request_id or "", [])
                if row.item_id == event.item_id
            ),
            None,
        )
        if match is not None:
            relevant_ranks[event.event_type].append(match)
    results.extend(
        [
            _metric(
                "delayed_quality.mrr",
                sum(reciprocal) / len(reciprocal) if reciprocal else None,
                len(reciprocal),
                status="healthy" if reciprocal else "insufficient_data",
            ),
            _metric(
                "delayed_quality.groups_no_recovered_positive",
                float(sum(not outcomes.get(request_id) for request_id in groups)),
                len(groups),
            ),
            _metric(
                "delayed_quality.groups_fewer_than_k",
                float(sum(len(rows) < max(ks) for rows in by_request.values()) if ks else 0),
                len(groups),
            ),
            _metric(
                "delayed_quality.average_clicked_rank",
                sum(relevant_ranks["click"]) / len(relevant_ranks["click"])
                if relevant_ranks["click"]
                else None,
                len(relevant_ranks["click"]),
                status="healthy" if relevant_ranks["click"] else "insufficient_data",
            ),
            _metric(
                "delayed_quality.average_purchased_rank",
                sum(relevant_ranks["purchase"]) / len(relevant_ranks["purchase"])
                if relevant_ranks["purchase"]
                else None,
                len(relevant_ranks["purchase"]),
                status="healthy" if relevant_ranks["purchase"] else "insufficient_data",
            ),
            _metric(
                "delayed_quality.candidate_recall",
                None,
                0,
                status="insufficient_data",
                metadata={"reason": "candidate rows are not persisted in online request records"},
            ),
        ]
    )
    for rank in sorted({row.rank for row in data["impressions"]}):
        shown = [row for row in data["impressions"] if row.rank == rank]
        clicked = len(relevant_ranks["click"]) and sum(
            value == rank for value in relevant_ranks["click"]
        )
        purchased = len(relevant_ranks["purchase"]) and sum(
            value == rank for value in relevant_ranks["purchase"]
        )
        results.append(
            _metric(
                f"delayed_quality.click_rate.rank_{rank}", float(clicked) / len(shown), len(shown)
            )
        )
        results.append(
            _metric(
                f"delayed_quality.conversion_rate.rank_{rank}",
                float(purchased) / len(shown),
                len(shown),
            )
        )
    return results


def retrieval_source_metrics(
    data: dict[str, Any], configuration: dict[str, Any]
) -> list[MetricResult]:
    """Measure source usage, overlap, rank, fallback, and unique relevant contribution."""
    source_by_request: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    source_pairs: dict[str, set[tuple[str, str]]] = defaultdict(set)
    source_ranks: dict[str, list[int]] = defaultdict(list)
    fallbacks: Counter[str] = Counter()
    outputs: Counter[str] = Counter()
    outcomes = _outcomes(data, configuration)
    for row in data["impressions"]:
        for source in row.retrieval_sources:
            source_by_request[row.recommendation_request_id][source].add(row.item_id)
            source_pairs[source].add((row.recommendation_request_id, row.item_id))
            source_ranks[source].append(int(row.source_ranks.get(source, row.rank)))
            outputs[source] += 1
            if row.provenance.get("fallback") or row.provenance.get("fallback_reason"):
                fallbacks[source] += 1
    configured = {str(value) for value in configuration.get("sources", [])}
    configured.update(source_pairs)
    names = sorted(configured)
    overlap_input = {
        source: {
            request_id: values.get(source, set())
            for request_id, values in source_by_request.items()
        }
        for source in names
    }
    overlap = source_overlap(overlap_input)
    unique = unique_source_items(dict(source_pairs)) if source_pairs else {}
    results: list[MetricResult] = []
    request_count = len(data["requests"])
    failures: Counter[str] = Counter()
    retrieval_usage = Counter(
        str(row.retrieval_configuration_id)
        for row in data["requests"]
        if row.retrieval_configuration_id
    )
    version_usage: Counter[tuple[str, str]] = Counter()
    for row in data["requests"]:
        for source in getattr(row, "context", {}).get("retrieval_source_failures", []):
            failures[str(source)] += 1
    for row in data["impressions"]:
        versions = getattr(row, "provenance", {}).get("source_model_versions", {})
        for source, version in versions.items():
            version_usage[(str(source), str(version))] += 1
    for source in names:
        relevant = sum(
            item in outcomes.get(request_id, set()) for request_id, item in source_pairs[source]
        )
        future_relevant = sum(len(values) for values in outcomes.values())
        unique_relevant = sum(
            item in outcomes.get(request_id, set())
            for request_id, item in unique.get(source, set())
        )
        served = sum(bool(values.get(source)) for values in source_by_request.values())
        results.extend(
            [
                _metric(
                    f"retrieval_source.{source}.candidates", float(outputs[source]), outputs[source]
                ),
                _metric(
                    f"retrieval_source.{source}.failure_count",
                    float(failures[source]),
                    request_count,
                ),
                _metric(
                    f"retrieval_source.{source}.failure_rate",
                    failures[source] / request_count if request_count else None,
                    request_count,
                    status="healthy" if request_count else "insufficient_data",
                ),
                _metric(
                    f"retrieval_source.{source}.fallback_count",
                    float(fallbacks[source]),
                    outputs[source],
                ),
                _metric(
                    f"retrieval_source.{source}.usage_rate",
                    served / request_count if request_count else None,
                    request_count,
                    status="healthy" if request_count else "insufficient_data",
                ),
                _metric(
                    f"retrieval_source.{source}.fallback_rate",
                    fallbacks[source] / outputs[source] if outputs[source] else None,
                    outputs[source],
                ),
                _metric(
                    f"retrieval_source.{source}.unique_contribution",
                    float(len(unique.get(source, set()))),
                    outputs[source],
                ),
                _metric(
                    f"retrieval_source.{source}.relevant_recovered",
                    float(relevant),
                    outputs[source],
                ),
                _metric(
                    f"retrieval_source.{source}.candidate_recall",
                    relevant / future_relevant if future_relevant else None,
                    future_relevant,
                    status="healthy" if future_relevant else "insufficient_data",
                    metadata={
                        "definition": "relevant source candidates / all linked relevant items"
                    },
                ),
                _metric(
                    f"retrieval_source.{source}.unique_relevant_recovered",
                    float(unique_relevant),
                    outputs[source],
                ),
                _metric(
                    f"retrieval_source.{source}.average_rank",
                    sum(source_ranks[source]) / len(source_ranks[source])
                    if source_ranks[source]
                    else None,
                    len(source_ranks[source]),
                    status="healthy" if source_ranks[source] else "insufficient_data",
                ),
                _metric(
                    f"retrieval_source.{source}.median_rank",
                    float(median(source_ranks[source])) if source_ranks[source] else None,
                    len(source_ranks[source]),
                    status="healthy" if source_ranks[source] else "insufficient_data",
                ),
            ]
        )
    for (source, version), count in sorted(version_usage.items()):
        results.append(
            _metric(
                f"retrieval_source.{source}.model_version_usage.{version}",
                float(count),
                outputs[source],
            )
        )
    for identifier, count in sorted(retrieval_usage.items()):
        results.append(
            _metric(
                f"retrieval_configuration.usage.{identifier}",
                float(count),
                request_count,
                metadata={"data_source": configuration.get("data_source", "live")},
            )
        )
    for left in names:
        for right in names:
            results.append(
                _metric(
                    f"retrieval_source.overlap.{left}.{right}",
                    overlap[left][right],
                    request_count,
                    metadata={
                        "method": "mean per-request Jaccard",
                        "data_source": configuration.get("data_source", "live"),
                    },
                )
            )
    if not results:
        results.append(
            _metric(
                "retrieval_source.status",
                None,
                0,
                status="insufficient_data",
                metadata={"reason": "no impressions"},
            )
        )
    return results


def popularity_band_metrics(
    data: dict[str, Any], configuration: dict[str, Any]
) -> list[MetricResult]:
    """Resolve immutable popularity bands solely from persisted TRAIN interactions."""
    request_config = {
        row.recommendation_request_id: row.retrieval_configuration_id for row in data["requests"]
    }
    profiles = data["popularity_profiles"]
    if not profiles:
        return [
            _metric(
                "popularity_band.status",
                None,
                0,
                status="insufficient_data",
                metadata={
                    "reason": "no checksum-verified TRAIN-derived popularity profile is available",
                    "profile_version": None,
                },
            )
        ]
    exposures: Counter[str] = Counter()
    items: dict[str, set[str]] = defaultdict(set)
    outcome_counts: dict[str, Counter[str]] = {
        "click": Counter(),
        "purchase": Counter(),
    }
    resolved: dict[tuple[str, str], str] = {}
    for config_id, profile in profiles.items():
        for item, band in popularity_bands(profile["training_counts"]).items():
            resolved[(config_id, item)] = band
    for row in data["impressions"]:
        config_id = request_config.get(row.recommendation_request_id)
        band = resolved.get((str(config_id), row.item_id), "unknown")
        exposures[band] += 1
        items[band].add(row.item_id)
    for event, request_id in _attributed_events(data, configuration):
        config_id = request_config.get(request_id)
        if event.event_type in outcome_counts and event.item_id:
            outcome_counts[event.event_type][
                resolved.get((str(config_id), event.item_id), "unknown")
            ] += 1
    total = sum(exposures.values())
    shown_by_request: dict[str, set[str]] = defaultdict(set)
    for row in data["impressions"]:
        shown_by_request[row.recommendation_request_id].add(row.item_id)
    candidate_by_request: dict[str, set[str]] = defaultdict(set)
    candidate_counts: Counter[str] = Counter()
    candidate_items: dict[str, set[str]] = defaultdict(set)
    candidate_profile_mismatches = 0
    for row in data.get("candidates", []):
        expected_profile = profiles.get(row.retrieval_configuration_id)
        if (
            expected_profile is None
            or row.popularity_profile_version != expected_profile["profile_version"]
        ):
            candidate_profile_mismatches += 1
            continue
        expected_band = resolved.get((row.retrieval_configuration_id, row.item_id), "unknown")
        if row.popularity_band != expected_band:
            candidate_profile_mismatches += 1
            continue
        candidate_by_request[row.recommendation_request_id].add(row.item_id)
        candidate_counts[row.popularity_band] += 1
        candidate_items[row.popularity_band].add(row.item_id)
    relevant_by_band: dict[str, int] = Counter()
    recovered_by_band: dict[str, int] = Counter()
    candidate_recovered_by_band: dict[str, int] = Counter()
    requests_without_candidate_positive: set[str] = set()
    request_by_id = {row.recommendation_request_id: row for row in data["requests"]}
    outcome_window = timedelta(
        seconds=int(configuration.get("attribution_window_seconds", 604_800))
    )
    request_outcomes: dict[tuple[str, str, str], Any] = {}
    for event in data["events"]:
        request = request_by_id.get(event.recommendation_request_id)
        request_created_at = (
            getattr(request, "created_at", event.event_timestamp) if request else None
        )
        if (
            request
            and request_created_at
            and event.item_id
            and event.event_type in {"click", "add_to_cart", "purchase"}
            and request_created_at <= event.event_timestamp <= request_created_at + outcome_window
        ):
            request_outcomes[
                (request.recommendation_request_id, event.item_id, event.event_type)
            ] = event
    for request_id, item_id, _ in sorted(request_outcomes):
        config_id = request_config.get(request_id)
        band = resolved.get((str(config_id), str(item_id)), "unknown")
        relevant_by_band[band] += 1
        recovered_by_band[band] += int(str(item_id) in shown_by_request[request_id])
        recovered = str(item_id) in candidate_by_request[request_id]
        candidate_recovered_by_band[band] += int(recovered)
        if not recovered:
            requests_without_candidate_positive.add(request_id)
    results = []
    for band in ("head", "mid_tail", "long_tail", "unknown"):
        results.extend(
            [
                _metric(
                    f"popularity_band.{band}.exposure_share",
                    exposures[band] / total if total else None,
                    total,
                    status="healthy" if total else "insufficient_data",
                    metadata={
                        "profile_versions": sorted(
                            {profile["profile_version"] for profile in profiles.values()}
                        ),
                        "definition": "training-interaction cumulative volume 20/30/50",
                    },
                ),
                _metric(
                    f"popularity_band.{band}.ranking_recall",
                    recovered_by_band[band] / relevant_by_band[band]
                    if relevant_by_band[band]
                    else None,
                    relevant_by_band[band],
                    status="healthy" if relevant_by_band[band] else "insufficient_data",
                ),
                _metric(
                    f"popularity_band.{band}.candidate_recall",
                    candidate_recovered_by_band[band] / relevant_by_band[band]
                    if relevant_by_band[band]
                    else None,
                    relevant_by_band[band],
                    status=(
                        "healthy"
                        if relevant_by_band[band] and not candidate_profile_mismatches
                        else "insufficient_data"
                    ),
                    metadata={
                        "reason": (
                            None
                            if relevant_by_band[band] and not candidate_profile_mismatches
                            else "no attributed labels or compatible candidate evidence"
                        ),
                        "candidate_count": candidate_counts[band],
                        "candidate_catalog_coverage_count": len(candidate_items[band]),
                        "profile_mismatches": candidate_profile_mismatches,
                        "requests_without_recovered_positive": len(
                            requests_without_candidate_positive
                        ),
                    },
                ),
                _metric(
                    f"popularity_band.{band}.catalog_coverage_count", float(len(items[band])), total
                ),
                _metric(
                    f"popularity_band.{band}.clicked_outcomes",
                    float(outcome_counts["click"][band]),
                    total,
                ),
                _metric(
                    f"popularity_band.{band}.purchased_outcomes",
                    float(outcome_counts["purchase"][band]),
                    total,
                ),
            ]
        )
    return results


def experiment_integrity_metrics(
    data: dict[str, Any], configuration: dict[str, Any]
) -> list[MetricResult]:
    assignments, requests, variants = data["assignments"], data["requests"], data["variants"]
    assigned = Counter(row.variant_id for row in assignments)
    exposed = Counter(row.variant_id or "unassigned" for row in requests)
    assignment_by_id = {row.assignment_id: row for row in assignments}
    missing = sum(row.experiment_id and not row.assignment_id for row in requests)
    cross = sum(
        bool(
            row.assignment_id
            and row.assignment_id in assignment_by_id
            and assignment_by_id[row.assignment_id].variant_id != row.variant_id
        )
        for row in requests
    )
    duplicate_users = len(assignments) - len({row.user_id for row in assignments})
    variants_by_id = {row.variant_id: row for row in variants}
    assignments_by_user: dict[str, set[str]] = defaultdict(set)
    for row in assignments:
        assignments_by_user[row.user_id].add(row.variant_id)
    instability = sum(len(values) > 1 for values in assignments_by_user.values())
    experiment = data.get("experiment")
    experiment_status = str(getattr(experiment, "status", ""))
    end_at = getattr(experiment, "end_at", None)
    after_completion = sum(bool(end_at and row.assigned_at > end_at) for row in assignments)
    paused_exposure = len(requests) if experiment_status.endswith("paused") else 0
    completed_exposure = len(requests) if experiment_status.endswith("completed") else 0
    artifact_mismatch = model_mismatch = uplift_mismatch = policy_mismatch = variant_mismatch = 0
    mutual_exclusion = ineligible = missing_impressions = missing_promotion = 0
    impressions_by_request = Counter(
        row.recommendation_request_id for row in data.get("impressions", [])
    )
    promotions_by_request = {row.recommendation_request_id for row in data.get("promotions", [])}
    for row in requests:
        variant = variants_by_id.get(row.variant_id)
        if variant:
            model_mismatch += int(
                bool(getattr(variant, "ranking_model_version_id", None))
                and getattr(row, "ranking_model_version_id", None)
                != variant.ranking_model_version_id
            )
            uplift_mismatch += int(
                bool(getattr(variant, "uplift_model_version_id", None))
                and getattr(row, "uplift_model_version_id", None) != variant.uplift_model_version_id
            )
            policy_mismatch += int(
                bool(getattr(variant, "targeting_policy_version_id", None))
                and getattr(row, "targeting_policy_version_id", None)
                != variant.targeting_policy_version_id
            )
            variant_mismatch += int(
                bool(getattr(variant, "retrieval_configuration_id", None))
                and getattr(row, "retrieval_configuration_id", None)
                != variant.retrieval_configuration_id
            )
            missing_promotion += int(
                getattr(variant, "promotion_enabled", False)
                and row.recommendation_request_id not in promotions_by_request
            )
        context = getattr(row, "context", {})
        artifact_mismatch += int(bool(context.get("artifact_version_mismatch")))
        mutual_exclusion += int(bool(context.get("mutual_exclusion_conflict")))
        ineligible += int(context.get("eligible") is False)
        missing_impressions += int(
            getattr(row, "returned_count", 0) > 0
            and not impressions_by_request[row.recommendation_request_id]
        )
    expected_analysis = configuration.get("analysis_version")
    actual_analysis = (
        getattr(experiment, "configuration", {}).get("analysis_version") if experiment else None
    )
    analysis_mismatch = int(bool(expected_analysis and actual_analysis != expected_analysis))
    allocations = {row.variant_id: row.allocation_basis_points for row in variants}
    srm = sample_ratio_mismatch(
        dict(assigned), allocations, int(configuration.get("minimum_sample_size", 50))
    )
    status = (
        "insufficient_data"
        if srm["p_value"] is None
        else "breach"
        if srm["status"] == "warning"
        else "healthy"
    )
    results = [
        _metric("experiment_integrity.assignment_count", float(len(assignments)), len(assignments)),
        _metric("experiment_integrity.exposure_count", float(len(requests)), len(requests)),
        _metric(
            "experiment_integrity.assignment_to_exposure_rate",
            len(requests) / len(assignments) if assignments else None,
            len(assignments),
            status="healthy" if assignments else "insufficient_data",
        ),
        _metric(
            "experiment_integrity.sample_ratio_mismatch_p_value",
            srm["p_value"],
            len(assignments),
            status=status,
            severity="critical" if status == "breach" else "info",
            metadata=srm,
        ),
        _metric(
            "experiment_integrity.duplicate_assignments",
            float(duplicate_users),
            len(assignments),
            status="breach" if duplicate_users else "healthy",
            severity="critical" if duplicate_users else "info",
        ),
        _metric(
            "experiment_integrity.assignment_instability",
            float(instability),
            len(assignments),
            status="breach" if instability else "healthy",
            severity="critical" if instability else "info",
        ),
        _metric(
            "experiment_integrity.missing_assignment_before_exposure",
            float(missing),
            len(requests),
            status="breach" if missing else "healthy",
            severity="critical" if missing else "info",
        ),
        _metric(
            "experiment_integrity.cross_variant_exposure",
            float(cross),
            len(requests),
            status="breach" if cross else "healthy",
            severity="critical" if cross else "info",
        ),
    ]
    critical_checks = {
        "assignment_after_completion": after_completion,
        "exposure_while_paused": paused_exposure,
        "exposure_while_completed": completed_exposure,
        "artifact_version_mismatch": artifact_mismatch,
        "variant_configuration_mismatch": variant_mismatch,
        "model_version_mismatch": model_mismatch,
        "uplift_model_version_mismatch": uplift_mismatch,
        "policy_version_mismatch": policy_mismatch,
        "mutual_exclusion_conflict": mutual_exclusion,
        "ineligible_user_exposure": ineligible,
        "missing_impressions": missing_impressions,
        "missing_promotion_decision": missing_promotion,
        "analysis_version_mismatch": analysis_mismatch,
    }
    for name, count in critical_checks.items():
        results.append(
            _metric(
                f"experiment_integrity.{name}",
                float(count),
                len(requests) or len(assignments),
                status="breach" if count else "healthy",
                severity="critical" if count else "info",
            )
        )
    invalid = bool(
        instability or duplicate_users or missing or cross or any(critical_checks.values())
    )
    results.append(
        _metric(
            "experiment_integrity.suitable_for_analysis",
            0.0 if invalid else 1.0,
            len(requests),
            status="invalid_for_analysis" if invalid else "healthy",
            severity="critical" if invalid else "info",
        )
    )
    for variant in sorted(set(assigned) | set(exposed)):
        results.append(
            _metric(
                f"experiment_integrity.assignment_count.{variant}",
                float(assigned[variant]),
                len(assignments),
            )
        )
        results.append(
            _metric(
                f"experiment_integrity.exposure_count.{variant}",
                float(exposed[variant]),
                len(requests),
            )
        )
    return results


def policy_metrics(data: dict[str, Any], configuration: dict[str, Any]) -> list[MetricResult]:
    promotions = data["promotions"]
    if not promotions:
        return [
            _metric(
                "policy.status",
                None,
                0,
                status="insufficient_data",
                metadata={"reason": "no promotion decisions"},
            )
        ]
    offered = sum(row.offered for row in promotions)
    costs = [float(row.expected_cost or 0) for row in promotions]
    profits = [float(row.expected_incremental_profit or 0) for row in promotions]
    uplifts = [
        float(row.estimated_uplift) for row in promotions if row.estimated_uplift is not None
    ]
    fallback = sum("fallback" in row.reason.lower() for row in promotions)
    source_label = str(configuration.get("data_source", "observational"))
    randomized = bool(configuration.get("randomized_treatment_evidence"))
    policies = Counter(
        str(getattr(row, "targeting_policy_version_id", None) or "missing") for row in promotions
    )
    uplift_models = Counter(
        str(getattr(row, "uplift_model_version_id", None) or "missing") for row in promotions
    )
    mismatches = sum(
        bool(getattr(row, "configuration", {}).get("expected_uplift_model_version_id"))
        and getattr(row, "configuration", {}).get("expected_uplift_model_version_id")
        != getattr(row, "uplift_model_version_id", None)
        for row in promotions
    )
    artifact_failures = sum(
        bool(getattr(row, "metadata_", {}).get("artifact_failure")) for row in promotions
    )
    missing_features = sum(
        int(getattr(row, "metadata_", {}).get("missing_feature_count", 0)) for row in promotions
    )
    default_features = sum(
        int(getattr(row, "metadata_", {}).get("default_feature_count", 0)) for row in promotions
    )
    invalid_features = sum(
        int(getattr(row, "metadata_", {}).get("invalid_feature_count", 0)) for row in promotions
    )
    feature_total = sum(
        int(getattr(row, "metadata_", {}).get("feature_count", 0)) for row in promotions
    )
    budget = configuration.get("budget")
    consumed = sum(costs)
    revenues = [float(getattr(row, "expected_incremental_revenue", 0) or 0) for row in promotions]
    realized = sum(
        float(row.revenue or 0) - float(row.promotion_cost or 0)
        for row in data.get("attributions", [])
    )
    warning = {
        "causal_metrics_computed": False,
        "reason": "traffic is observational unless randomized assignment is explicitly established",
        "data_source": source_label,
    }
    results = [
        _metric("policy.targeting_rate", offered / len(promotions), len(promotions)),
        _metric("policy.offer_rate", offered / len(promotions), len(promotions)),
        _metric(
            "policy.no_offer_rate", (len(promotions) - offered) / len(promotions), len(promotions)
        ),
        _metric("policy.fallback_rate", fallback / len(promotions), len(promotions)),
        _metric("policy.expected_cost_total", sum(costs), len(promotions)),
        _metric("policy.expected_incremental_revenue_total", sum(revenues), len(promotions)),
        _metric("policy.expected_incremental_profit_total", sum(profits), len(promotions)),
        _metric(
            "policy.budget_configured",
            float(budget) if budget is not None else None,
            len(promotions),
        ),
        _metric("policy.budget_consumed", consumed, len(promotions)),
        _metric(
            "policy.budget_remaining",
            max(0.0, float(budget) - consumed) if budget is not None else None,
            len(promotions),
        ),
        _metric(
            "policy.predicted_uplift_mean",
            sum(uplifts) / len(uplifts) if uplifts else None,
            len(uplifts),
        ),
        _metric(
            "policy.model_policy_mismatch",
            float(mismatches),
            len(promotions),
            status="breach" if mismatches else "healthy",
            severity="critical" if mismatches else "info",
        ),
        _metric("policy.artifact_failure_count", float(artifact_failures), len(promotions)),
        _metric(
            "policy.missing_feature_rate",
            missing_features / feature_total if feature_total else None,
            feature_total,
            status="healthy" if feature_total else "insufficient_data",
        ),
        _metric(
            "policy.default_feature_rate",
            default_features / feature_total if feature_total else None,
            feature_total,
            status="healthy" if feature_total else "insufficient_data",
        ),
        _metric(
            "policy.invalid_feature_rate",
            invalid_features / feature_total if feature_total else None,
            feature_total,
            status="healthy" if feature_total else "insufficient_data",
        ),
        _metric(
            f"policy.realized_{'simulated' if source_label == 'simulated' else 'replay'}_value",
            realized if source_label in {"simulated", "replay"} else None,
            len(data.get("attributions", [])),
            status="healthy" if source_label in {"simulated", "replay"} else "unavailable",
            metadata={"data_source": source_label},
        ),
        _metric(
            "policy.causal_metrics",
            None,
            len(promotions),
            status="healthy" if randomized else "unavailable",
            metadata={**warning, "randomized_treatment_evidence": randomized},
        ),
    ]
    for version, count in sorted(policies.items()):
        results.append(_metric(f"policy.version_usage.{version}", float(count), len(promotions)))
    for version, count in sorted(uplift_models.items()):
        results.append(
            _metric(f"policy.uplift_model_usage.{version}", float(count), len(promotions))
        )
    for name, values in (("predicted_uplift", uplifts), ("expected_incremental_profit", profits)):
        if values:
            results.extend(
                [
                    _metric(f"policy.{name}.minimum", min(values), len(values)),
                    _metric(f"policy.{name}.maximum", max(values), len(values)),
                    _metric(f"policy.{name}.median", float(median(values)), len(values)),
                ]
            )
    return results


def replay_integrity_metrics(
    data: dict[str, Any], configuration: dict[str, Any]
) -> list[MetricResult]:
    events = data["events_ingestion_order"]
    last_by_user: dict[str, Any] = {}
    violations = 0
    for event in events:
        previous = last_by_user.get(event.user_id)
        if previous is not None and event.event_timestamp < previous:
            violations += 1
        last_by_user[event.user_id] = event.event_timestamp
    duplicates = len(events) - len({event.event_id for event in events})
    global_violations = sum(
        right.event_timestamp < left.event_timestamp
        for left, right in zip(events, events[1:], strict=False)
    )
    requests = data["requests"]
    duplicate_requests = len(requests) - len({row.recommendation_request_id for row in requests})
    replay = data.get("replay")
    assignment_inconsistent = sum(
        bool(row.assignment_id) and not row.variant_id for row in requests
    )
    expected_source = int(configuration.get("source_event_count", len(events)))
    processed = int(getattr(replay, "processed_event_count", len(events)))
    failed = int(getattr(replay, "failed_event_count", 0))
    reconciliation = abs(expected_source - (processed + failed))
    checkpoint = dict(getattr(replay, "checkpoint", {}) or {})
    checkpoint_count = int(checkpoint.get("processed_event_count", processed))
    checkpoint_violation = int(checkpoint_count > processed or checkpoint_count < 0)
    resume_failure = int(
        bool(checkpoint.get("resume_from")) and not checkpoint.get("resume_verified", False)
    )
    expected_trigger = configuration.get("trigger")
    trigger_failure = int(bool(expected_trigger and checkpoint.get("trigger") != expected_trigger))
    heartbeat = checkpoint.get("heartbeat_at")
    stale = 0
    if heartbeat and str(getattr(replay, "status", "")).endswith("running"):
        parsed = datetime.fromisoformat(str(heartbeat).replace("Z", "+00:00"))
        stale = int(
            datetime.now(UTC) - parsed
            > timedelta(seconds=int(configuration.get("stalled_after_seconds", 300)))
        )
    artifact_failure = 0
    artifact_path = getattr(replay, "artifact_path", None)
    artifact_checksum = getattr(replay, "artifact_checksum", None)
    if artifact_path or artifact_checksum:
        manifest = Path(str(artifact_path)) / "manifest.json"
        artifact_failure = int(
            not manifest.is_file()
            or not artifact_checksum
            or sha256_file(manifest) != artifact_checksum
        )
    expected_model = configuration.get("model_version_id")
    expected_experiment = getattr(replay, "experiment_id", None)
    expected_dataset = getattr(replay, "dataset_version_id", None)
    model_mismatch = sum(
        bool(expected_model) and row.ranking_model_version_id != expected_model for row in requests
    )
    experiment_mismatch = sum(row.experiment_id != expected_experiment for row in requests)
    dataset_mismatch = int(
        bool(configuration.get("dataset_version_id"))
        and configuration["dataset_version_id"] != expected_dataset
    )
    checks = {
        "global_order_violations": global_violations,
        "per_user_order_violations": violations,
        "duplicate_events": duplicates,
        "duplicate_requests": duplicate_requests,
        "assignment_inconsistency": assignment_inconsistent,
        "checkpoint_monotonicity_failures": checkpoint_violation,
        "resume_failures": resume_failure,
        "source_reconciliation_failures": reconciliation,
        "processed_failed_total_mismatch": reconciliation,
        "trigger_failures": trigger_failure,
        "stalled_runs": stale,
        "heartbeat_stale": stale,
        "artifact_checksum_failures": artifact_failure,
        "model_version_mismatches": model_mismatch,
        "experiment_version_mismatches": experiment_mismatch,
        "dataset_version_mismatches": dataset_mismatch,
        "unsafe_retry_duplicates": duplicate_requests + duplicates,
    }
    results = [
        _metric(
            f"replay_integrity.{name}",
            float(value),
            len(events) or len(requests),
            status="breach" if value else "healthy",
            severity="critical" if value else "info",
        )
        for name, value in checks.items()
    ]
    suitable = not any(checks.values()) and replay is not None
    results.append(
        _metric(
            "replay_integrity.suitable_for_analysis",
            1.0 if suitable else 0.0,
            len(events),
            status="healthy" if suitable else "invalid_for_analysis",
            severity="info" if suitable else "critical",
        )
    )
    return results


def first_class_metrics(
    monitoring_type: str, data: dict[str, Any], configuration: dict[str, Any]
) -> list[MetricResult] | None:
    calculators = {
        "delayed_quality": delayed_quality_metrics,
        "retrieval_sources": retrieval_source_metrics,
        "popularity_bands": popularity_band_metrics,
        "experiment_integrity": experiment_integrity_metrics,
        "policy": policy_metrics,
        "replay_integrity": replay_integrity_metrics,
    }
    calculator = calculators.get(monitoring_type)
    return calculator(data, configuration) if calculator else None

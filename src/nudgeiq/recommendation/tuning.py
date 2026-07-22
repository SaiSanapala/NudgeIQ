"""Small, validation-only ALS tuning utilities; no test-split interface exists here."""

import json
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from typing import Any


@dataclass(frozen=True)
class TuningTrial:
    trial_id: str
    configuration: dict[str, Any]


def trial_id(dataset_version_id: str, configuration: dict[str, Any]) -> str:
    payload = json.dumps(
        {"dataset": dataset_version_id, "configuration": configuration}, sort_keys=True
    )
    return f"als-trial-{sha256(payload.encode()).hexdigest()[:16]}"


def parse_search_space(config: dict[str, Any], maximum_trials: int = 12) -> list[dict[str, Any]]:
    """Accept an approved list or a deterministic, deliberately capped grid."""
    if maximum_trials <= 0:
        raise ValueError("maximum_trials must be positive")
    explicit = config.get("configurations")
    if explicit is not None:
        if not isinstance(explicit, list) or not all(isinstance(value, dict) for value in explicit):
            raise ValueError("configurations must be a list of objects")
        values = [dict(value) for value in explicit]
    else:
        keys = ("factors", "regularization", "alpha", "iterations")
        missing = [key for key in keys if key not in config]
        if missing:
            raise ValueError(f"missing tuning dimensions: {missing}")
        values = [
            dict(zip(keys, combination, strict=True))
            for combination in product(*(config[key] for key in keys))
        ]
    unique = {json.dumps(value, sort_keys=True): value for value in values}
    return [unique[key] for key in sorted(unique)[:maximum_trials]]


def build_trials(
    dataset_version_id: str, config: dict[str, Any], maximum_trials: int = 12
) -> list[TuningTrial]:
    return [
        TuningTrial(trial_id(dataset_version_id, value), value)
        for value in parse_search_space(config, maximum_trials)
    ]


def select_best_trial(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """NDCG@10, Recall@20, coverage, then deterministic complexity and trial identity."""
    succeeded = [trial for trial in trials if trial.get("status") == "completed"]
    if not succeeded:
        raise ValueError("no completed tuning trials")

    def rank(value: dict[str, Any]) -> tuple[float, float, float, int, str]:
        metrics = value["metrics"]
        return (
            -metrics.get("ndcg@10", 0.0),
            -metrics.get("recall@20", 0.0),
            -metrics.get("user_coverage@10", 0.0),
            int(value["configuration"].get("factors", 0)),
            value["trial_id"],
        )

    return min(succeeded, key=rank)

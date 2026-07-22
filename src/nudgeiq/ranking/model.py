"""LightGBM LambdaMART wrapper with strict grouped input and feature ordering."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from nudgeiq.ranking.registry import FEATURE_ORDER
from nudgeiq.ranking.schemas import RankingRow
from nudgeiq.ranking.validation import ordered_group_sizes


@dataclass(frozen=True)
class RankerConfiguration:
    n_estimators: int = 100
    learning_rate: float = 0.05
    num_leaves: int = 31
    max_depth: int = -1
    min_child_samples: int = 10
    feature_fraction: float = 0.9
    bagging_fraction: float = 0.9
    reg_alpha: float = 0.0
    reg_lambda: float = 0.1
    random_seed: int = 42

    def validate(self) -> None:
        if not 1 <= self.n_estimators <= 2000:
            raise ValueError("n_estimators must be between 1 and 2000")
        if not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        if self.num_leaves < 2 or self.min_child_samples < 1:
            raise ValueError("num_leaves and min_child_samples are invalid")
        if not 0 < self.feature_fraction <= 1 or not 0 < self.bagging_fraction <= 1:
            raise ValueError("feature and bagging fractions must be in (0, 1]")
        if self.reg_alpha < 0 or self.reg_lambda < 0:
            raise ValueError("regularization must not be negative")


def matrix(rows: list[RankingRow], feature_order: tuple[str, ...]) -> np.ndarray[Any, Any]:
    if feature_order != FEATURE_ORDER:
        raise ValueError("ranker feature order does not match feature registry")
    return np.asarray(
        [[row.features[name] for name in feature_order] for row in rows], dtype=np.float64
    )


class LambdaMARTRanker:
    model_name = "lambdamart"

    def __init__(self, configuration: RankerConfiguration | None = None) -> None:
        self.configuration = configuration or RankerConfiguration()
        self.configuration.validate()
        self.feature_order = FEATURE_ORDER
        self.model: lgb.LGBMRanker | None = None
        self.model_version = "unfitted"

    def fit(self, rows: list[RankingRow]) -> "LambdaMARTRanker":
        if any(row.split_name != "train" for row in rows):
            raise ValueError("LambdaMART fitting accepts ranking TRAIN groups only")
        groups = ordered_group_sizes(rows)
        labels = np.asarray([row.label for row in rows], dtype=np.int32)
        if not np.any(labels > 0):
            raise ValueError("ranking training data has no positive labels")
        config = self.configuration
        self.model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=config.n_estimators,
            learning_rate=config.learning_rate,
            num_leaves=config.num_leaves,
            max_depth=config.max_depth,
            min_child_samples=config.min_child_samples,
            colsample_bytree=config.feature_fraction,
            subsample=config.bagging_fraction,
            reg_alpha=config.reg_alpha,
            reg_lambda=config.reg_lambda,
            random_state=config.random_seed,
            n_jobs=1,
            verbosity=-1,
        )
        self.model.fit(
            matrix(rows, self.feature_order),
            labels,
            group=groups,
        )
        return self

    def predict(self, rows: list[RankingRow]) -> np.ndarray[Any, Any]:
        if self.model is None:
            raise ValueError("ranker is not fitted")
        if any(tuple(row.features) != self.feature_order for row in rows):
            raise ValueError("prediction features are missing or incorrectly ordered")
        return np.asarray(self.model.predict(matrix(rows, self.feature_order)), dtype=np.float64)

    def feature_importance(self) -> dict[str, dict[str, float]]:
        if self.model is None or self.model.booster_ is None:
            raise ValueError("ranker is not fitted")
        return {
            kind: dict(
                zip(
                    self.feature_order,
                    (float(value) for value in self.model.booster_.feature_importance(kind)),
                    strict=True,
                )
            )
            for kind in ("gain", "split")
        }

    def write_artifact_files(self, directory: Path) -> list[str]:
        if self.model is None or self.model.booster_ is None:
            raise ValueError("ranker is not fitted")
        (directory / "feature-order.json").write_text(json.dumps(self.feature_order) + "\n")
        (directory / "configuration.json").write_text(
            json.dumps(asdict(self.configuration), indent=2, sort_keys=True) + "\n"
        )
        self.model.booster_.save_model(str(directory / "model.txt"))
        return ["feature-order.json", "configuration.json", "model.txt"]

    def save(self, path: str, metadata: dict[str, object]) -> dict[str, object]:
        from nudgeiq.recommendation.artifacts import save_model

        return save_model(self, path, metadata)

    @classmethod
    def load(cls, path: str) -> "LambdaMARTRanker":
        from nudgeiq.recommendation.artifacts import load_model

        model, _ = load_model(path, cls)
        return model

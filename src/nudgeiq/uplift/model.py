"""Deterministic two-model and transformed-outcome uplift estimators."""

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression

from nudgeiq.recommendation.artifacts import load_model, save_model
from nudgeiq.uplift.schemas import UpliftRow, validate_feature_order


@dataclass(frozen=True)
class UpliftModelConfiguration:
    max_iter: int = 300
    regularization: float = 1.0
    n_estimators: int = 100
    max_depth: int = 5
    random_seed: int = 20260722


class UpliftEstimator(Protocol):
    model_name: str
    model_version: str
    feature_order: tuple[str, ...]

    def fit(self, rows: tuple[UpliftRow, ...]) -> "UpliftEstimator": ...
    def predict_uplift(self, rows: tuple[UpliftRow, ...]) -> np.ndarray: ...
    def predict_treated(self, rows: tuple[UpliftRow, ...]) -> np.ndarray: ...
    def predict_propensity(self, rows: tuple[UpliftRow, ...]) -> np.ndarray: ...
    def save(self, path: str, metadata: dict[str, Any]) -> dict[str, Any]: ...


def transformed_outcome(
    outcome: np.ndarray, treatment: np.ndarray, probability: float
) -> np.ndarray:
    if not 0 < probability < 1:
        raise ValueError("assignment probability must be in (0, 1)")
    return outcome * (treatment - probability) / (probability * (1.0 - probability))


class _FeatureMixin:
    feature_order: tuple[str, ...]

    def _matrix(self, rows: tuple[UpliftRow, ...]) -> np.ndarray:
        validate_feature_order(self.feature_order)
        for row in rows:
            if tuple(row.features) != self.feature_order:
                raise ValueError("uplift prediction feature order is missing or reordered")
        return np.asarray([[row.features[name] for name in self.feature_order] for row in rows])

    def save(self, path: str, metadata: dict[str, Any]) -> dict[str, Any]:
        return save_model(self, path, metadata)

    @classmethod
    def load(cls, path: str) -> Any:
        model, _ = load_model(path, cls)
        return model


class TwoModelUplift(_FeatureMixin):
    model_name = "two_model_uplift"

    def __init__(self, configuration: UpliftModelConfiguration) -> None:
        self.configuration = configuration
        self.model_version = "untrained"
        self.feature_order: tuple[str, ...] = ()
        self.treated_model: Any = LogisticRegression(
            C=configuration.regularization,
            max_iter=configuration.max_iter,
            random_state=configuration.random_seed,
        )
        self.control_model: Any = LogisticRegression(
            C=configuration.regularization,
            max_iter=configuration.max_iter,
            random_state=configuration.random_seed,
        )
        self.propensity_model: Any = LogisticRegression(
            C=configuration.regularization,
            max_iter=configuration.max_iter,
            random_state=configuration.random_seed,
        )

    def fit(self, rows: tuple[UpliftRow, ...]) -> "TwoModelUplift":
        if not rows or any(row.split_name != "train" for row in rows):
            raise ValueError("uplift model fitting requires persisted TRAIN contexts only")
        self.feature_order = tuple(rows[0].features)
        matrix = self._matrix(rows)
        treatment = np.asarray([row.treatment for row in rows])
        outcomes = np.asarray([row.observed_outcome for row in rows])
        for arm, model in ((1, self.treated_model), (0, self.control_model)):
            mask = treatment == arm
            if not mask.sum():
                raise ValueError(f"treatment arm {arm} has no randomized observations")
            if len(np.unique(outcomes[mask])) < 2:
                model = DummyClassifier(strategy="constant", constant=int(outcomes[mask][0]))
                if arm:
                    self.treated_model = model
                else:
                    self.control_model = model
            model.fit(matrix[mask], outcomes[mask])
        if len(np.unique(outcomes)) < 2:
            self.propensity_model = DummyClassifier(strategy="constant", constant=int(outcomes[0]))
        self.propensity_model.fit(matrix, outcomes)
        return self

    @staticmethod
    def _positive_probability(model: Any, matrix: np.ndarray) -> np.ndarray:
        probabilities = model.predict_proba(matrix)
        classes = list(model.classes_)
        if 1 not in classes:
            return np.zeros(len(matrix))
        return np.asarray(probabilities[:, classes.index(1)], dtype=float)

    def predict_treated(self, rows: tuple[UpliftRow, ...]) -> np.ndarray:
        return self._positive_probability(self.treated_model, self._matrix(rows))

    def predict_control(self, rows: tuple[UpliftRow, ...]) -> np.ndarray:
        return self._positive_probability(self.control_model, self._matrix(rows))

    def predict_uplift(self, rows: tuple[UpliftRow, ...]) -> np.ndarray:
        return np.asarray(self.predict_treated(rows) - self.predict_control(rows), dtype=float)

    def predict_propensity(self, rows: tuple[UpliftRow, ...]) -> np.ndarray:
        return self._positive_probability(self.propensity_model, self._matrix(rows))


class TransformedOutcomeUplift(_FeatureMixin):
    model_name = "transformed_outcome_uplift"

    def __init__(self, configuration: UpliftModelConfiguration) -> None:
        self.configuration = configuration
        self.model_version = "untrained"
        self.feature_order: tuple[str, ...] = ()
        self.assignment_probability = 0.5
        self.outcome_model = RandomForestRegressor(
            n_estimators=configuration.n_estimators,
            max_depth=configuration.max_depth,
            random_state=configuration.random_seed,
            n_jobs=1,
        )
        self.propensity_model: Any = LogisticRegression(
            C=configuration.regularization,
            max_iter=configuration.max_iter,
            random_state=configuration.random_seed,
        )

    def fit(self, rows: tuple[UpliftRow, ...]) -> "TransformedOutcomeUplift":
        if not rows or any(row.split_name != "train" for row in rows):
            raise ValueError("uplift model fitting requires persisted TRAIN contexts only")
        self.feature_order = tuple(rows[0].features)
        matrix = self._matrix(rows)
        outcomes = np.asarray([row.observed_outcome for row in rows], dtype=float)
        treatment = np.asarray([row.treatment for row in rows], dtype=float)
        self.assignment_probability = float(rows[0].assignment_probability)
        self.outcome_model.fit(
            matrix, transformed_outcome(outcomes, treatment, self.assignment_probability)
        )
        if len(np.unique(outcomes)) < 2:
            self.propensity_model = DummyClassifier(strategy="constant", constant=int(outcomes[0]))
        self.propensity_model.fit(matrix, outcomes)
        return self

    def predict_uplift(self, rows: tuple[UpliftRow, ...]) -> np.ndarray:
        return np.asarray(
            np.clip(self.outcome_model.predict(self._matrix(rows)), -1.0, 1.0), dtype=float
        )

    def predict_treated(self, rows: tuple[UpliftRow, ...]) -> np.ndarray:
        return TwoModelUplift._positive_probability(self.propensity_model, self._matrix(rows))

    def predict_propensity(self, rows: tuple[UpliftRow, ...]) -> np.ndarray:
        return self.predict_treated(rows)

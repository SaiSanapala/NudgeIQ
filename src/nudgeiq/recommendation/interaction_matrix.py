"""Deterministic sparse implicit-feedback matrices built from persisted TRAIN events."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from math import exp, log

import numpy as np
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from nudgeiq.recommendation.popularity import DEFAULT_WEIGHTS, event_weight
from nudgeiq.recommendation.schemas import TrainingEvent, validate_training_events


@dataclass(frozen=True)
class InteractionMatrix:
    matrix: csr_matrix
    user_ids: tuple[str, ...]
    item_ids: tuple[str, ...]
    total_strength: float

    @property
    def sparsity(self) -> float:
        denominator = self.matrix.shape[0] * self.matrix.shape[1]
        return float(1.0 - (float(self.matrix.nnz) / denominator)) if denominator else 1.0


def build_interaction_matrix(
    events: list[TrainingEvent],
    cutoff: datetime,
    *,
    weights: dict[str, float] | None = None,
    alpha: float = 20.0,
    half_life_days: float | None = None,
    logarithmic: bool = False,
) -> InteractionMatrix:
    """Aggregate train-only events into CSR confidence values, never a dense matrix."""
    validate_training_events(events, cutoff)
    if alpha < 0:
        raise ValueError("alpha must be nonnegative")
    if half_life_days is not None and half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    resolved_weights = weights or DEFAULT_WEIGHTS
    users = tuple(sorted({event.user_id for event in events}))
    items = tuple(sorted({event.item_id for event in events}))
    user_index = {value: index for index, value in enumerate(users)}
    item_index = {value: index for index, value in enumerate(items)}
    strengths: defaultdict[tuple[int, int], float] = defaultdict(float)
    for event in events:
        strength = event_weight(event, resolved_weights)
        if half_life_days is not None:
            age_days = max(0.0, (cutoff - event.timestamp).total_seconds() / 86400)
            strength *= exp(-log(2) * age_days / half_life_days)
        strengths[(user_index[event.user_id], item_index[event.item_id])] += strength
    if not strengths:
        raise ValueError("training interactions have no positive weighted events")
    rows, columns, values = zip(
        *(
            (row, column, log1p(value) if logarithmic else value)
            for (row, column), value in strengths.items()
        ),
        strict=True,
    )
    # implicit ALS consumes a sparse confidence/preference matrix. alpha scales observed strength.
    data = np.asarray(values, dtype=np.float32) * float(alpha)
    matrix = csr_matrix((data, (rows, columns)), shape=(len(users), len(items)), dtype=np.float32)
    matrix.sum_duplicates()
    if matrix.nnz == 0:
        raise ValueError("training interaction matrix is empty")
    return InteractionMatrix(matrix, users, items, float(sum(values)))


def log1p(value: float) -> float:
    """Avoid importing a second numerical dependency for this scalar transformation."""
    from math import log1p as _log1p

    return float(_log1p(value))

"""Manually verifiable causal simulation, uplift, and policy primitives."""

import argparse
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nudgeiq.models.data import EventType, SplitName
from nudgeiq.recommendation.artifacts import ArtifactError, load_model
from nudgeiq.recommendation.schemas import TrainingEvent
from nudgeiq.uplift import cli as uplift_cli
from nudgeiq.uplift.artifacts import load_uplift_dataset, save_uplift_dataset
from nudgeiq.uplift.metrics import (
    decile_analysis,
    evaluate_uplift,
    ipw_effect,
    qini_coefficient,
    uplift_at,
    uplift_curve,
)
from nudgeiq.uplift.model import (
    TransformedOutcomeUplift,
    TwoModelUplift,
    UpliftModelConfiguration,
    transformed_outcome,
)
from nudgeiq.uplift.policy import (
    PolicyConfiguration,
    evaluate_policy,
    incremental_profit_scores,
    select_policy,
)
from nudgeiq.uplift.schemas import (
    FEATURE_ORDER,
    HiddenTruth,
    PromotionConfiguration,
    UpliftDataset,
    UpliftRow,
    validate_feature_order,
)
from nudgeiq.uplift.simulation import (
    hidden_probabilities,
    simulate_dataset,
    stable_sigmoid,
    treatment_balance,
    uplift_dataset_version_id,
)

NOW = datetime(2024, 1, 1, tzinfo=UTC)


def features(seed: float = 1.0) -> dict[str, float]:
    return {name: seed + index / 100 for index, name in enumerate(FEATURE_ORDER)}


def row(
    identifier: str,
    treatment: int,
    outcome: int,
    *,
    split: str = "train",
    seed: float = 1.0,
) -> UpliftRow:
    values = features(seed)
    return UpliftRow(
        identifier,
        "user-" + identifier,
        "item-" + identifier,
        NOW,
        split,
        treatment,
        outcome,
        values["expected_order_value"],
        treatment * outcome * 10.0,
        outcome * 100.0,
        outcome * (35.0 - treatment * 10.0),
        0.5,
        values,
    )


def event(index: int, split: SplitName) -> TrainingEvent:
    kinds = [EventType.VIEW, EventType.CLICK, EventType.ADD_TO_CART, EventType.PURCHASE]
    return TrainingEvent(
        f"e-{split.value}-{index}",
        f"u-{index % 10}",
        f"i-{index % 20}",
        kinds[index % len(kinds)],
        NOW + timedelta(hours=index + (100 if split is SplitName.VALIDATION else 0)),
        split,
        f"c-{index % 3}",
    )


def test_probability_and_hidden_effect_bounds() -> None:
    assert stable_sigmoid(1000) == pytest.approx(1.0)
    assert stable_sigmoid(-1000) == pytest.approx(0.0)
    p0, p1, tau = hidden_probabilities(features())
    assert 0.01 <= p0 <= 0.95
    assert 0.01 <= p1 <= 0.99
    assert tau == pytest.approx(p1 - p0)
    assert -0.08 <= tau <= 0.22


def test_randomized_simulation_is_deterministic_and_isolated() -> None:
    train = [event(index, SplitName.TRAIN) for index in range(60)]
    validation = [event(index, SplitName.VALIDATION) for index in range(20)]
    config = PromotionConfiguration(random_seed=7)
    first = simulate_dataset("dataset-v1", train, validation, config)
    second = simulate_dataset("dataset-v1", train, validation, config)
    assert first == second
    assert {item.split_name for item in first.rows} == {"train", "validation"}
    assert all(tuple(item.features) == FEATURE_ORDER for item in first.rows)
    assert not {"tau_true", "p_control_true", "observed_outcome"}.intersection(FEATURE_ORDER)
    balance = treatment_balance(first.rows)
    assert balance["treated"] + balance["control"] == 80
    assert 0.25 < balance["treatment_rate"] < 0.75
    assert uplift_dataset_version_id("dataset-v1", config) == first.uplift_dataset_version_id


def test_simulation_rejects_wrong_splits_and_invalid_assignment() -> None:
    train = [event(index, SplitName.TRAIN) for index in range(3)]
    validation = [event(index, SplitName.VALIDATION) for index in range(3)]
    with pytest.raises(ValueError, match="probability"):
        simulate_dataset(
            "dataset", train, validation, PromotionConfiguration(assignment_probability=1)
        )
    with pytest.raises(ValueError, match="non-TRAIN"):
        simulate_dataset("dataset", validation, validation, PromotionConfiguration())
    with pytest.raises(ValueError, match="another split"):
        simulate_dataset("dataset", train, train, PromotionConfiguration())
    with pytest.raises(ValueError, match="discount"):
        PromotionConfiguration(discount_percentage=1).validate()
    with pytest.raises(ValueError, match="margin"):
        PromotionConfiguration(gross_margin_rate=0).validate()
    with pytest.raises(ValueError, match="attribution"):
        PromotionConfiguration(attribution_window_hours=0).validate()


def test_feature_contamination_and_temporal_test_access_are_blocked() -> None:
    with pytest.raises(ValueError, match="prohibited"):
        validate_feature_order((*FEATURE_ORDER[:-1], "tau_true"))
    dataset = UpliftDataset(
        "u",
        "d",
        "s",
        "f",
        FEATURE_ORDER,
        (row("a", 1, 1),),
        (HiddenTruth("a", 0.1, 0.2, 0.1, 0, 1),),
        PromotionConfiguration(),
    )
    with pytest.raises(ValueError, match="TEST is locked"):
        dataset.rows_for("test")


def test_uplift_dataset_artifact_checksums_and_hidden_separation(tmp_path: Path) -> None:
    dataset = UpliftDataset(
        "u",
        "d",
        "s",
        "f",
        FEATURE_ORDER,
        (row("a", 1, 1), row("b", 0, 0, split="validation")),
        (
            HiddenTruth("a", 0.1, 0.2, 0.1, 0, 1),
            HiddenTruth("b", 0.2, 0.15, -0.05, 0, 0),
        ),
        PromotionConfiguration(),
    )
    manifest = save_uplift_dataset(dataset, tmp_path / "dataset")
    restored, verified = load_uplift_dataset(tmp_path / "dataset", include_hidden_truth=True)
    assert restored == dataset
    assert manifest["hidden_truth_isolated"] is True
    assert verified["manifest_checksum"]
    assert "tau_true" not in restored.rows[0].model_record()
    visible_only, _ = load_uplift_dataset(tmp_path / "dataset")
    assert visible_only.hidden_truth == ()
    (tmp_path / "dataset" / "hidden-truth.parquet").write_bytes(b"corrupt")
    with pytest.raises(ArtifactError, match="checksum"):
        load_uplift_dataset(tmp_path / "dataset")


def test_transformed_outcome_manual_values() -> None:
    outcomes = np.asarray([1.0, 1.0, 0.0])
    treatment = np.asarray([1.0, 0.0, 1.0])
    assert transformed_outcome(outcomes, treatment, 0.5).tolist() == [2.0, -2.0, 0.0]
    with pytest.raises(ValueError, match="probability"):
        transformed_outcome(outcomes, treatment, 0)


def training_rows() -> tuple[UpliftRow, ...]:
    return tuple(
        row(str(index), index % 2, (index // 2) % 2, seed=1.0 + index / 10) for index in range(20)
    )


def test_two_model_and_transformed_models_save_reload(tmp_path: Path) -> None:
    validation = tuple(replace(item, split_name="validation") for item in training_rows()[:4])
    for model in (
        TwoModelUplift(UpliftModelConfiguration()),
        TransformedOutcomeUplift(UpliftModelConfiguration(n_estimators=10, max_depth=2)),
    ):
        model.fit(training_rows())
        model.model_version = model.model_name + "-v1"
        before = model.predict_uplift(validation)
        manifest = model.save(str(tmp_path / model.model_name), {"feature_order": FEATURE_ORDER})
        restored: Any
        restored, verified = load_model(tmp_path / model.model_name)
        assert verified["manifest_checksum"] == manifest["manifest_checksum"]
        assert np.array_equal(before, restored.predict_uplift(validation))
    with pytest.raises(ValueError, match="TRAIN"):
        TwoModelUplift(UpliftModelConfiguration()).fit(validation)
    contaminated = (replace(training_rows()[0], features=dict(reversed(features().items()))),)
    with pytest.raises(ValueError, match="order"):
        TwoModelUplift(UpliftModelConfiguration()).fit(contaminated)


def test_uplift_models_handle_constant_observed_outcomes() -> None:
    constant = tuple(row(str(index), index % 2, 0, seed=1.0 + index / 10) for index in range(10))
    validation = tuple(replace(item, split_name="validation") for item in constant[:2])
    two_model = TwoModelUplift(UpliftModelConfiguration()).fit(constant)
    transformed = TransformedOutcomeUplift(
        UpliftModelConfiguration(n_estimators=5, max_depth=2)
    ).fit(constant)
    assert two_model.predict_uplift(validation).tolist() == [0.0, 0.0]
    assert transformed.predict_propensity(validation).tolist() == [0.0, 0.0]


def test_ipw_qini_uplift_curve_and_deciles_manual() -> None:
    rows = (row("a", 1, 1), row("b", 0, 0, seed=2))
    scores = np.asarray([1.0, 0.0])
    assert ipw_effect(rows).tolist() == [2.0, 0.0]
    assert uplift_curve(rows, scores) == {
        "fraction": [0.0, 0.5, 1.0],
        "gain": [0.0, 1.0, 1.0],
    }
    assert qini_coefficient(rows, scores) == pytest.approx(0.25)
    assert uplift_at(rows, scores, 0.5) == 2.0
    deciles = decile_analysis(rows, scores, {"a": 0.2, "b": 0.0})
    assert sum(item["users"] for item in deciles) == 2
    report = evaluate_uplift(rows, scores, {"a": 0.2, "b": 0.0})
    assert report["qini_coefficient"] == pytest.approx(0.25)
    assert "pehe_simulation_only" in report
    with pytest.raises(ValueError, match="score count"):
        uplift_curve(rows, np.asarray([1.0]))


def test_profit_scores_and_deterministic_budget_policy() -> None:
    rows = (row("b", 1, 1), row("a", 0, 0, seed=2), row("c", 1, 0, seed=3))
    uplift = np.asarray([0.2, 0.2, -0.1])
    propensity = np.asarray([0.2, 0.2, 0.2])
    profit = incremental_profit_scores(
        rows, uplift, propensity, PromotionConfiguration(discount_percentage=0.1)
    )
    assert profit[0] > 0
    assert profit[2] < 0
    decisions = select_policy(
        rows,
        uplift,
        propensity,
        profit,
        PolicyConfiguration("profit", maximum_target_fraction=0.5),
    )
    assert decisions.sum() == 1
    budgeted = select_policy(
        rows,
        uplift,
        propensity,
        np.ones(3),
        PolicyConfiguration("profit", maximum_budget=1.0),
        expected_costs=np.asarray([2.0, 0.5, 2.0]),
    )
    assert budgeted.tolist() == [0, 1, 0]
    # Equal scores are resolved by context ID, so "a" wins over "b".
    equal = select_policy(
        rows,
        np.ones(3),
        np.ones(3),
        np.ones(3),
        PolicyConfiguration("profit", maximum_target_fraction=0.5),
    )
    assert equal.tolist() == [0, 1, 0]
    none = select_policy(rows, uplift, propensity, profit, PolicyConfiguration("none"))
    all_users = select_policy(rows, uplift, propensity, profit, PolicyConfiguration("all"))
    assert none.sum() == 0
    assert all_users.sum() == 3
    assert np.array_equal(
        select_policy(
            rows,
            uplift,
            propensity,
            profit,
            PolicyConfiguration("random", maximum_target_fraction=0.5, random_seed=4),
        ),
        select_policy(
            rows,
            uplift,
            propensity,
            profit,
            PolicyConfiguration("random", maximum_target_fraction=0.5, random_seed=4),
        ),
    )
    with pytest.raises(ValueError, match="unknown"):
        select_policy(rows, uplift, propensity, profit, PolicyConfiguration("invalid"))


def test_policy_value_uses_randomization_weights_and_costs() -> None:
    rows = (row("a", 1, 1), row("b", 0, 1))
    offer_all = evaluate_policy(rows, np.asarray([1, 1]))
    offer_none = evaluate_policy(rows, np.asarray([0, 0]))
    assert offer_all["estimated_net_profit_ipw"] == pytest.approx(50.0)
    assert offer_all["estimated_discount_cost_ipw"] == pytest.approx(20.0)
    assert offer_none["estimated_net_profit_ipw"] == pytest.approx(70.0)
    with pytest.raises(ValueError, match="count"):
        evaluate_policy(rows, np.asarray([1]))


@pytest.mark.parametrize(
    "arguments",
    [
        ["simulate", "dataset-v1"],
        ["validate-dataset", "uplift-v1"],
        ["train-two-model", "uplift-v1"],
        ["train-transformed-outcome", "uplift-v1"],
        ["tune", "uplift-v1"],
        ["evaluate", "model-v1", "--split", "validation"],
        ["compare", "model-v1"],
        ["build-policy", "model-v1", "--maximum-budget", "20"],
        ["evaluate-policy", "policy-v1"],
        ["inspect-context", "model-v1", "context-v1"],
    ],
)
def test_cli_parses_every_milestone_six_command(
    arguments: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def fake_run(args: argparse.Namespace) -> dict[str, str]:
        return {"command": str(args.command)}

    monkeypatch.setattr(uplift_cli, "_run", fake_run)
    monkeypatch.setattr("sys.argv", ["nudgeiq.uplift.cli", *arguments])
    uplift_cli.main()
    assert f'"command": "{arguments[0]}"' in capsys.readouterr().out


def test_cli_returns_nonzero_on_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def fail(_: argparse.Namespace) -> dict[str, str]:
        raise ValueError("synthetic failure")

    monkeypatch.setattr(uplift_cli, "_run", fail)
    monkeypatch.setattr("sys.argv", ["nudgeiq.uplift.cli", "compare", "model-v1"])
    with pytest.raises(SystemExit) as error:
        uplift_cli.main()
    assert error.value.code == 1
    assert "synthetic failure" in capsys.readouterr().err

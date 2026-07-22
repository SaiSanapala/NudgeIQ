import pytest

from nudgeiq.recommendation.tuning import build_trials, parse_search_space, select_best_trial
from nudgeiq.retrieval.analysis import (
    ablation_combinations,
    band_recall,
    jaccard,
    popularity_bands,
    source_overlap,
    unique_source_items,
)


def test_tuning_search_is_capped_deterministic_and_tie_breaks() -> None:
    search = {"factors": [64, 32], "regularization": [0.05], "alpha": [20, 10], "iterations": [20]}
    assert len(parse_search_space(search, 2)) == 2
    trials = build_trials("dataset", search, 2)
    assert trials == build_trials("dataset", search, 2)
    selected = select_best_trial(
        [
            {
                "trial_id": "b",
                "configuration": {"factors": 64},
                "status": "completed",
                "metrics": {"ndcg@10": 0.2, "recall@20": 0.3, "user_coverage@10": 1},
                "training_seconds": 2,
            },
            {
                "trial_id": "a",
                "configuration": {"factors": 32},
                "status": "completed",
                "metrics": {"ndcg@10": 0.2, "recall@20": 0.3, "user_coverage@10": 1},
                "training_seconds": 2,
            },
            {"trial_id": "failed", "configuration": {}, "status": "failed"},
        ]
    )
    assert selected["trial_id"] == "a"


def test_training_only_tail_bands_and_source_overlap_are_manual() -> None:
    bands = popularity_bands({"head": 8, "mid": 7, "tail": 5})
    assert bands == {"head": "head", "mid": "mid_tail", "tail": "long_tail"}
    assert jaccard({"a", "b"}, {"b", "c"}) == 1 / 3
    overlap = source_overlap({"a": {"u": {"x", "y"}}, "b": {"u": {"y", "z"}}})
    assert overlap["a"]["b"] == 1 / 3
    unique = unique_source_items({"a": {("u", "x"), ("u", "y")}, "b": {("u", "y")}})
    assert unique["a"] == {("u", "x")}
    recalled = band_recall({"u": {"head", "tail"}}, {"u": {"tail"}}, bands)
    assert recalled["long_tail"] == {"sample_size": 1, "recall": 1.0}


def test_invalid_tuning_inputs_fail_clearly() -> None:
    with pytest.raises(ValueError, match="missing tuning"):
        parse_search_space({"factors": [32]}, 2)
    with pytest.raises(ValueError, match="no completed"):
        select_best_trial([{"status": "failed"}])


def test_ablation_sets_include_single_combined_and_leave_one_out() -> None:
    combinations = ablation_combinations({"als", "item_cf", "category", "popularity"})
    assert combinations["als_only"] == ["als"]
    assert combinations["als_plus_item_cf_plus_category"] == ["als", "item_cf", "category"]
    assert combinations["all_sources"] == ["als", "category", "item_cf", "popularity"]
    assert combinations["all_except_als"] == ["category", "item_cf", "popularity"]

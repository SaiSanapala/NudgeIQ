"""Strict ranking group and temporal validation."""

from collections import defaultdict

from nudgeiq.ranking.schemas import RankingDataset, RankingRow


def ordered_group_sizes(rows: list[RankingRow]) -> list[int]:
    if not rows:
        raise ValueError("ranking rows must not be empty")
    sizes: list[int] = []
    previous = rows[0].query_id
    seen: set[str] = set()
    count = 0
    for row in rows:
        if row.query_id != previous:
            seen.add(previous)
            if row.query_id in seen:
                raise ValueError("ranking group rows are not contiguous")
            sizes.append(count)
            previous, count = row.query_id, 0
        count += 1
    sizes.append(count)
    return sizes


def validate_ranking_dataset(dataset: RankingDataset) -> dict[str, int]:
    if not dataset.rows:
        raise ValueError("ranking dataset is empty")
    groups: dict[str, list[RankingRow]] = defaultdict(list)
    for row in dataset.rows:
        groups[row.query_id].append(row)
        if not 0 <= row.label <= 4:
            raise ValueError("ranking labels must be integer grades from zero through four")
        if not row.prediction_timestamp < row.label_window_end:
            raise ValueError("feature cutoff must precede label window end")
        if set(row.features) != set(dataset.feature_order):
            raise ValueError("ranking row feature set is malformed")
    for group in groups.values():
        if len({row.user_id for row in group}) != 1:
            raise ValueError("ranking group mixes users")
        if len({row.split_name for row in group}) != 1:
            raise ValueError("ranking group mixes temporal splits")
        if len({row.item_id for row in group}) != len(group):
            raise ValueError("ranking group contains duplicate candidate items")
        if len({row.prediction_timestamp for row in group}) != 1:
            raise ValueError("ranking group mixes feature cutoffs")
    sizes = ordered_group_sizes(list(dataset.rows))
    if sum(sizes) != len(dataset.rows):
        raise AssertionError("group sizes do not sum to ranking row count")
    return {"groups": len(groups), "rows": len(dataset.rows)}

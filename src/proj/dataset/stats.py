from __future__ import annotations

from collections import Counter

from proj.dataset.schema import PairRecord


def summarize_pairs(pairs: list[PairRecord]) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    by_category = Counter(pair.category.value for pair in pairs)
    by_task_type = Counter(pair.task_type for pair in pairs)
    by_split = Counter(pair.split.value for pair in pairs)
    return dict(by_category), dict(by_task_type), dict(by_split)

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class PairCategory(Enum):
    EXACT_MATCH = "exact_match"
    SEMANTIC_NEAR = "semantic_near"
    SEMANTIC_FAR = "semantic_far"


class DatasetSplit(Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


@dataclass(frozen=True)
class SeedExample:
    seed_id: str
    task_type: str
    intent_id: str
    text: str
    variant_role: str
    facts: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    risk_tags: list[str] = field(default_factory=list)
    source_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairRecord:
    pair_id: str
    q_seed_id: str
    c_seed_id: str
    category: PairCategory
    split: DatasetSplit
    task_type: str
    q_task_type: str
    c_task_type: str
    q_variant_role: str
    c_variant_role: str
    q_intent_id: str
    c_intent_id: str
    shared_intent_id: str | None
    candidate_distance_label: str
    q_text: str
    c_text: str
    q_facts: list[str]
    c_facts: list[str]
    q_constraints: list[str]
    c_constraints: list[str]
    q_risk_tags: list[str]
    c_risk_tags: list[str]
    risk_tags: list[str]
    generation_rule: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["category"] = self.category.value
        payload["split"] = self.split.value
        return payload


@dataclass(frozen=True)
class DatasetManifest:
    dataset_name: str
    generated_at: str
    seed_file: str
    seed_count: int
    pair_count: int
    semantic_far_per_seed: int
    counts_by_category: dict[str, int]
    counts_by_task_type: dict[str, int]
    counts_by_split: dict[str, int]

    @classmethod
    def create(
        cls,
        *,
        dataset_name: str,
        seed_file: str,
        seed_count: int,
        pair_count: int,
        semantic_far_per_seed: int,
        counts_by_category: dict[str, int],
        counts_by_task_type: dict[str, int],
        counts_by_split: dict[str, int],
    ) -> "DatasetManifest":
        return cls(
            dataset_name=dataset_name,
            generated_at=datetime.now(timezone.utc).isoformat(),
            seed_file=seed_file,
            seed_count=seed_count,
            pair_count=pair_count,
            semantic_far_per_seed=semantic_far_per_seed,
            counts_by_category=counts_by_category,
            counts_by_task_type=counts_by_task_type,
            counts_by_split=counts_by_split,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations

from proj.dataset.schema import DatasetSplit, PairCategory, PairRecord, SeedExample


@dataclass(frozen=True)
class BuildConfig:
    semantic_far_per_seed: int = 2


def build_pairs(seeds: list[SeedExample], config: BuildConfig) -> list[PairRecord]:
    sorted_seeds = sorted(seeds, key=lambda item: (item.task_type, item.intent_id, item.seed_id))
    pairs: list[PairRecord] = []
    pairs.extend(_build_exact_pairs(sorted_seeds))
    pairs.extend(_build_semantic_near_pairs(sorted_seeds))
    pairs.extend(_build_semantic_far_pairs(sorted_seeds, config.semantic_far_per_seed))
    return pairs


def _build_exact_pairs(seeds: list[SeedExample]) -> list[PairRecord]:
    return [
        _make_pair(
            q_seed=seed,
            c_seed=seed,
            category=PairCategory.EXACT_MATCH,
            generation_rule="self_pair",
        )
        for seed in seeds
    ]


def _build_semantic_near_pairs(seeds: list[SeedExample]) -> list[PairRecord]:
    by_intent: dict[tuple[str, str], list[SeedExample]] = {}
    for seed in seeds:
        by_intent.setdefault((seed.task_type, seed.intent_id), []).append(seed)

    pairs: list[PairRecord] = []
    for _, group in sorted(by_intent.items()):
        ordered_group = sorted(group, key=lambda item: item.seed_id)
        if len(ordered_group) < 2:
            continue
        for q_seed, c_seed in permutations(ordered_group, 2):
            if q_seed.text == c_seed.text:
                continue
            pairs.append(
                _make_pair(
                    q_seed=q_seed,
                    c_seed=c_seed,
                    category=PairCategory.SEMANTIC_NEAR,
                    generation_rule="same_intent_different_surface_form",
                )
            )
    return pairs


def _build_semantic_far_pairs(
    seeds: list[SeedExample], semantic_far_per_seed: int
) -> list[PairRecord]:
    pairs: list[PairRecord] = []
    for q_seed in seeds:
        grouped_candidates: dict[tuple[bool, str, str], list[SeedExample]] = defaultdict(list)
        for candidate in seeds:
            if candidate.intent_id == q_seed.intent_id:
                continue
            group_key = (
                candidate.task_type == q_seed.task_type,
                candidate.task_type,
                candidate.intent_id,
            )
            grouped_candidates[group_key].append(candidate)

        ordered_group_keys = sorted(
            grouped_candidates,
            key=lambda item: (
                not item[0],
                item[1],
                item[2],
            ),
        )
        ordered_groups = [
            sorted(grouped_candidates[group_key], key=lambda item: item.seed_id)
            for group_key in ordered_group_keys
        ]

        selected_candidates: list[SeedExample] = []
        round_index = 0
        while len(selected_candidates) < semantic_far_per_seed:
            appended_in_round = False
            for group in ordered_groups:
                if round_index < len(group):
                    selected_candidates.append(group[round_index])
                    appended_in_round = True
                    if len(selected_candidates) == semantic_far_per_seed:
                        break
            if not appended_in_round:
                break
            round_index += 1

        for c_seed in selected_candidates:
            pairs.append(
                _make_pair(
                    q_seed=q_seed,
                    c_seed=c_seed,
                    category=PairCategory.SEMANTIC_FAR,
                    generation_rule="balanced_different_intent_round_robin",
                )
            )
    return pairs


def _make_pair(
    *,
    q_seed: SeedExample,
    c_seed: SeedExample,
    category: PairCategory,
    generation_rule: str,
) -> PairRecord:
    split = _assign_split(q_seed.intent_id)
    risk_tags = sorted(set(q_seed.risk_tags) | set(c_seed.risk_tags))
    shared_intent_id = q_seed.intent_id if q_seed.intent_id == c_seed.intent_id else None
    pair_id = _build_pair_id(category, q_seed.seed_id, c_seed.seed_id)
    candidate_distance_label = _label_candidate_distance(q_seed, c_seed, category)
    return PairRecord(
        pair_id=pair_id,
        q_seed_id=q_seed.seed_id,
        c_seed_id=c_seed.seed_id,
        category=category,
        split=split,
        task_type=q_seed.task_type,
        q_task_type=q_seed.task_type,
        c_task_type=c_seed.task_type,
        q_variant_role=q_seed.variant_role,
        c_variant_role=c_seed.variant_role,
        q_intent_id=q_seed.intent_id,
        c_intent_id=c_seed.intent_id,
        shared_intent_id=shared_intent_id,
        candidate_distance_label=candidate_distance_label,
        q_text=q_seed.text,
        c_text=c_seed.text,
        q_facts=list(q_seed.facts),
        c_facts=list(c_seed.facts),
        q_constraints=list(q_seed.constraints),
        c_constraints=list(c_seed.constraints),
        q_risk_tags=list(q_seed.risk_tags),
        c_risk_tags=list(c_seed.risk_tags),
        risk_tags=risk_tags,
        generation_rule=generation_rule,
    )


def _build_pair_id(category: PairCategory, q_seed_id: str, c_seed_id: str) -> str:
    raw = f"{category.value}:{q_seed_id}:{c_seed_id}"
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]
    return f"{category.value}-{digest}"


def _label_candidate_distance(
    q_seed: SeedExample,
    c_seed: SeedExample,
    category: PairCategory,
) -> str:
    if category is PairCategory.EXACT_MATCH:
        return "identical_seed"
    if category is PairCategory.SEMANTIC_NEAR:
        return "same_intent_different_surface_form"
    if q_seed.task_type == c_seed.task_type:
        return "different_intent_same_task_type"
    return "different_intent_different_task_type"


def _assign_split(intent_id: str) -> DatasetSplit:
    digest = hashlib.md5(intent_id.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 70:
        return DatasetSplit.TRAIN
    if bucket < 85:
        return DatasetSplit.VALIDATION
    return DatasetSplit.TEST

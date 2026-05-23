from __future__ import annotations

import hashlib
import random

from proj.dataset.schema import PairCategory, PairRecord
from proj.stage1.replay_schema import LayerReplay, PairReplayRecord


def build_synthetic_replay_records(
    pairs: list[PairRecord], *, layer_count: int, vector_size: int
) -> list[PairReplayRecord]:
    return [
        _build_record(pair, layer_count=layer_count, vector_size=vector_size)
        for pair in pairs
    ]


def _build_record(pair: PairRecord, *, layer_count: int, vector_size: int) -> PairReplayRecord:
    randomizer = random.Random(_seed_from_pair(pair.pair_id))
    closeness = _category_closeness(pair.category)
    layers: list[LayerReplay] = []
    for layer_index in range(layer_count):
        q_key = _base_vector(randomizer, vector_size)
        q_value = _base_vector(randomizer, vector_size)
        layers.append(
            LayerReplay(
                layer_index=layer_index,
                q_key=q_key,
                c_key=_paired_vector(randomizer, q_key, closeness),
                q_value=q_value,
                c_value=_paired_vector(randomizer, q_value, closeness),
            )
        )

    baseline_logits = _base_vector(randomizer, vector_size)
    substituted_logits = _paired_vector(randomizer, baseline_logits, closeness)
    baseline_hidden = _base_vector(randomizer, vector_size)
    substituted_hidden = _paired_vector(randomizer, baseline_hidden, closeness)
    baseline_attention = _probability_like_vector(randomizer, vector_size)
    substituted_attention = _paired_probability_vector(
        randomizer, baseline_attention, closeness
    )

    baseline_text = pair.q_text
    substituted_text = _substituted_text(pair, closeness)
    return PairReplayRecord(
        pair_id=pair.pair_id,
        layers=layers,
        baseline_logits=baseline_logits,
        substituted_logits=substituted_logits,
        baseline_hidden=baseline_hidden,
        substituted_hidden=substituted_hidden,
        baseline_attention=baseline_attention,
        substituted_attention=substituted_attention,
        baseline_text=baseline_text,
        substituted_text=substituted_text,
        provenance="synthetic",
        notes=[f"synthetic_closeness={closeness:.2f}"],
    )


def _base_vector(randomizer: random.Random, size: int) -> list[float]:
    return [randomizer.uniform(-1.0, 1.0) for _ in range(size)]


def _paired_vector(
    randomizer: random.Random,
    base: list[float],
    closeness: float,
) -> list[float]:
    noise_scale = max(0.02, 1.0 - closeness)
    return [value + randomizer.uniform(-noise_scale, noise_scale) for value in base]


def _probability_like_vector(randomizer: random.Random, size: int) -> list[float]:
    raw = [abs(randomizer.uniform(0.0, 1.0)) + 0.01 for _ in range(size)]
    total = sum(raw)
    return [value / total for value in raw]


def _paired_probability_vector(
    randomizer: random.Random,
    base: list[float],
    closeness: float,
) -> list[float]:
    noise_scale = max(0.01, 0.35 - (closeness * 0.3))
    perturbed = [max(0.0001, value + randomizer.uniform(-noise_scale, noise_scale)) for value in base]
    total = sum(perturbed)
    return [value / total for value in perturbed]


def _substituted_text(pair: PairRecord, closeness: float) -> str:
    if pair.category is PairCategory.EXACT_MATCH:
        return pair.q_text
    if pair.category is PairCategory.SEMANTIC_NEAR:
        return pair.c_text
    if closeness < 0.35:
        return f"[mismatch] {pair.c_text}"
    return pair.c_text


def _category_closeness(category: PairCategory) -> float:
    if category is PairCategory.EXACT_MATCH:
        return 0.98
    if category is PairCategory.SEMANTIC_NEAR:
        return 0.72
    return 0.22


def _seed_from_pair(pair_id: str) -> int:
    return int(hashlib.md5(pair_id.encode("utf-8")).hexdigest()[:8], 16)

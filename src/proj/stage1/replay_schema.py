from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class LayerReplay:
    layer_index: int
    q_key: list[float]
    c_key: list[float]
    q_value: list[float]
    c_value: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairReplayRecord:
    pair_id: str
    layers: list[LayerReplay]
    baseline_logits: list[float]
    substituted_logits: list[float]
    baseline_hidden: list[float]
    substituted_hidden: list[float]
    baseline_attention: list[float]
    substituted_attention: list[float]
    baseline_text: str
    substituted_text: str
    provenance: str = "synthetic"
    backend: str = "synthetic"
    model_name: str = ""
    q_token_count: int = 0
    c_token_count: int = 0
    continuation_token_count: int = 0
    artifact_path: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["layers"] = [layer.to_dict() for layer in self.layers]
        return payload


@dataclass(frozen=True)
class PairAnalysisRecord:
    pair_id: str
    category: str
    split: str
    task_type: str
    candidate_distance_label: str
    provenance: str
    backend: str
    model_name: str
    mean_key_cosine: float
    mean_value_cosine: float
    mean_key_l2: float
    mean_value_l2: float
    hidden_cosine: float
    attention_l1: float
    logits_kl: float
    text_similarity: float
    substitution_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

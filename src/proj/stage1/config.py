from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Stage1ExperimentConfig:
    backend: str = "synthetic"
    pairs_file: str = "data/generated/stage1_dataset/pairs.jsonl"
    replay_file: str = "data/generated/stage1_replay/replay_records.jsonl"
    output_dir: str = "data/generated/stage1_analysis"
    include_categories: list[str] = field(default_factory=list)
    include_splits: list[str] = field(default_factory=list)
    include_task_types: list[str] = field(default_factory=list)
    include_risk_tags: list[str] = field(default_factory=list)
    layer_count: int = 4
    vector_size: int = 8
    model_name_or_path: str = ""
    tokenizer_name_or_path: str = ""
    device: str = "cpu"
    torch_dtype: str = "float32"
    continuation_text: str = "Please continue the response with one concise sentence."
    max_pairs: int = 0
    collect_attentions: bool = False
    export_raw_artifacts: bool = False
    artifact_dir: str = "data/generated/stage1_artifacts"
    trust_remote_code: bool = False
    cache_dir: str = ""

    @classmethod
    def from_file(cls, path: str | Path) -> "Stage1ExperimentConfig":
        source = Path(path)
        with source.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Stage1ExperimentConfig":
        defaults = cls()
        return cls(
            backend=str(payload.get("backend", defaults.backend)),
            pairs_file=str(payload.get("pairs_file", defaults.pairs_file)),
            replay_file=str(payload.get("replay_file", defaults.replay_file)),
            output_dir=str(payload.get("output_dir", defaults.output_dir)),
            include_categories=_ensure_string_list(payload.get("include_categories", [])),
            include_splits=_ensure_string_list(payload.get("include_splits", [])),
            include_task_types=_ensure_string_list(payload.get("include_task_types", [])),
            include_risk_tags=_ensure_string_list(payload.get("include_risk_tags", [])),
            layer_count=int(payload.get("layer_count", defaults.layer_count)),
            vector_size=int(payload.get("vector_size", defaults.vector_size)),
            model_name_or_path=str(
                payload.get("model_name_or_path", defaults.model_name_or_path)
            ),
            tokenizer_name_or_path=str(
                payload.get("tokenizer_name_or_path", defaults.tokenizer_name_or_path)
            ),
            device=str(payload.get("device", defaults.device)),
            torch_dtype=str(payload.get("torch_dtype", defaults.torch_dtype)),
            continuation_text=str(
                payload.get("continuation_text", defaults.continuation_text)
            ),
            max_pairs=int(payload.get("max_pairs", defaults.max_pairs)),
            collect_attentions=bool(
                payload.get("collect_attentions", defaults.collect_attentions)
            ),
            export_raw_artifacts=bool(
                payload.get("export_raw_artifacts", defaults.export_raw_artifacts)
            ),
            artifact_dir=str(payload.get("artifact_dir", defaults.artifact_dir)),
            trust_remote_code=bool(
                payload.get("trust_remote_code", defaults.trust_remote_code)
            ),
            cache_dir=str(payload.get("cache_dir", defaults.cache_dir)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "pairs_file": self.pairs_file,
            "replay_file": self.replay_file,
            "output_dir": self.output_dir,
            "include_categories": self.include_categories,
            "include_splits": self.include_splits,
            "include_task_types": self.include_task_types,
            "include_risk_tags": self.include_risk_tags,
            "layer_count": self.layer_count,
            "vector_size": self.vector_size,
            "model_name_or_path": self.model_name_or_path,
            "tokenizer_name_or_path": self.tokenizer_name_or_path,
            "device": self.device,
            "torch_dtype": self.torch_dtype,
            "continuation_text": self.continuation_text,
            "max_pairs": self.max_pairs,
            "collect_attentions": self.collect_attentions,
            "export_raw_artifacts": self.export_raw_artifacts,
            "artifact_dir": self.artifact_dir,
            "trust_remote_code": self.trust_remote_code,
            "cache_dir": self.cache_dir,
        }


def _ensure_string_list(value: object) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError("Expected a list of strings")
    return list(value)

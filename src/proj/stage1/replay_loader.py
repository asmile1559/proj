from __future__ import annotations

import json
from pathlib import Path

from proj.stage1.replay_schema import LayerReplay, PairReplayRecord


class ReplayLoadError(ValueError):
    """Raised when replay records cannot be parsed."""


REQUIRED_FIELDS = {
    "pair_id",
    "layers",
    "baseline_logits",
    "substituted_logits",
    "baseline_hidden",
    "substituted_hidden",
    "baseline_attention",
    "substituted_attention",
    "baseline_text",
    "substituted_text",
}


def load_replay_records(path: str | Path) -> dict[str, PairReplayRecord]:
    source = Path(path)
    if not source.exists():
        raise ReplayLoadError(f"Replay file not found: {source}")

    records: dict[str, PairReplayRecord] = {}
    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ReplayLoadError(
                    f"Invalid JSON on line {line_number} of {source}: {exc}"
                ) from exc

            missing = sorted(REQUIRED_FIELDS - payload.keys())
            if missing:
                joined = ", ".join(missing)
                raise ReplayLoadError(
                    f"Missing required fields on line {line_number} of {source}: {joined}"
                )

            record = PairReplayRecord(
                pair_id=str(payload["pair_id"]),
                layers=[_layer_from_dict(item) for item in payload["layers"]],
                baseline_logits=_float_list(payload["baseline_logits"], "baseline_logits"),
                substituted_logits=_float_list(
                    payload["substituted_logits"], "substituted_logits"
                ),
                baseline_hidden=_float_list(payload["baseline_hidden"], "baseline_hidden"),
                substituted_hidden=_float_list(
                    payload["substituted_hidden"], "substituted_hidden"
                ),
                baseline_attention=_float_list(
                    payload["baseline_attention"], "baseline_attention"
                ),
                substituted_attention=_float_list(
                    payload["substituted_attention"], "substituted_attention"
                ),
                baseline_text=str(payload["baseline_text"]),
                substituted_text=str(payload["substituted_text"]),
                provenance=str(payload.get("provenance", "synthetic")),
                backend=str(payload.get("backend", payload.get("provenance", "synthetic"))),
                model_name=str(payload.get("model_name", "")),
                q_token_count=int(payload.get("q_token_count", 0)),
                c_token_count=int(payload.get("c_token_count", 0)),
                continuation_token_count=int(payload.get("continuation_token_count", 0)),
                artifact_path=_optional_string(payload.get("artifact_path")),
                notes=_string_list(payload.get("notes", []), "notes"),
            )
            records[record.pair_id] = record
    return records


def _layer_from_dict(payload: object) -> LayerReplay:
    if not isinstance(payload, dict):
        raise ReplayLoadError("Each layer payload must be a JSON object")
    return LayerReplay(
        layer_index=int(payload["layer_index"]),
        q_key=_float_list(payload["q_key"], "q_key"),
        c_key=_float_list(payload["c_key"], "c_key"),
        q_value=_float_list(payload["q_value"], "q_value"),
        c_value=_float_list(payload["c_value"], "c_value"),
    )


def _float_list(value: object, field_name: str) -> list[float]:
    if not isinstance(value, list):
        raise ReplayLoadError(f"{field_name} must be a list")
    try:
        return [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise ReplayLoadError(f"{field_name} must contain only numbers") from exc


def _string_list(value: object, field_name: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ReplayLoadError(f"{field_name} must be a list of strings")
    return list(value)


def _optional_string(value: object) -> str | None:
    if value is None:
        return None
    return str(value)

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from proj.dataset.schema import DatasetSplit, PairCategory, PairRecord


class PairLoadError(ValueError):
    """Raised when pair records cannot be loaded from disk."""


@dataclass(frozen=True)
class PairFilter:
    categories: set[str] = field(default_factory=set)
    splits: set[str] = field(default_factory=set)
    task_types: set[str] = field(default_factory=set)
    risk_tags: set[str] = field(default_factory=set)


def load_pairs(path: str | Path, pair_filter: PairFilter | None = None) -> list[PairRecord]:
    source = Path(path)
    if not source.exists():
        raise PairLoadError(f"Pair file not found: {source}")

    records: list[PairRecord] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PairLoadError(
                    f"Invalid JSON on line {line_number} of {source}: {exc}"
                ) from exc
            record = _pair_from_dict(payload, source, line_number)
            if _matches_filter(record, pair_filter):
                records.append(record)
    return sorted(records, key=lambda item: item.pair_id)


def _pair_from_dict(payload: dict[str, object], source: Path, line_number: int) -> PairRecord:
    try:
        return PairRecord(
            pair_id=str(payload["pair_id"]),
            q_seed_id=str(payload["q_seed_id"]),
            c_seed_id=str(payload["c_seed_id"]),
            category=PairCategory(str(payload["category"])),
            split=DatasetSplit(str(payload["split"])),
            task_type=str(payload["task_type"]),
            q_task_type=str(payload["q_task_type"]),
            c_task_type=str(payload["c_task_type"]),
            q_variant_role=str(payload["q_variant_role"]),
            c_variant_role=str(payload["c_variant_role"]),
            q_intent_id=str(payload["q_intent_id"]),
            c_intent_id=str(payload["c_intent_id"]),
            shared_intent_id=_optional_string(payload.get("shared_intent_id")),
            candidate_distance_label=str(payload["candidate_distance_label"]),
            q_text=str(payload["q_text"]),
            c_text=str(payload["c_text"]),
            q_facts=_string_list(payload.get("q_facts", []), "q_facts"),
            c_facts=_string_list(payload.get("c_facts", []), "c_facts"),
            q_constraints=_string_list(payload.get("q_constraints", []), "q_constraints"),
            c_constraints=_string_list(payload.get("c_constraints", []), "c_constraints"),
            q_risk_tags=_string_list(payload.get("q_risk_tags", []), "q_risk_tags"),
            c_risk_tags=_string_list(payload.get("c_risk_tags", []), "c_risk_tags"),
            risk_tags=_string_list(payload.get("risk_tags", []), "risk_tags"),
            generation_rule=str(payload["generation_rule"]),
        )
    except KeyError as exc:
        raise PairLoadError(
            f"Missing field {exc.args[0]!r} on line {line_number} of {source}"
        ) from exc
    except ValueError as exc:
        raise PairLoadError(
            f"Invalid pair value on line {line_number} of {source}: {exc}"
        ) from exc


def _matches_filter(record: PairRecord, pair_filter: PairFilter | None) -> bool:
    if pair_filter is None:
        return True
    if pair_filter.categories and record.category.value not in pair_filter.categories:
        return False
    if pair_filter.splits and record.split.value not in pair_filter.splits:
        return False
    if pair_filter.task_types and record.task_type not in pair_filter.task_types:
        return False
    if pair_filter.risk_tags and not pair_filter.risk_tags.intersection(record.risk_tags):
        return False
    return True


def _optional_string(value: object) -> str | None:
    if value is None:
        return None
    return str(value)


def _string_list(value: object, field_name: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{field_name} must be a list of strings")
    return list(value)

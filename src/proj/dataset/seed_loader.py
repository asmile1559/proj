from __future__ import annotations

import json
from pathlib import Path

from proj.dataset.schema import SeedExample


class SeedLoadError(ValueError):
    """Raised when the seed file cannot be parsed."""


REQUIRED_FIELDS = {
    "seed_id",
    "task_type",
    "intent_id",
    "text",
    "variant_role",
}


def load_seeds(seed_file: str | Path) -> list[SeedExample]:
    path = Path(seed_file)
    if not path.exists():
        raise SeedLoadError(f"Seed file not found: {path}")

    seeds: list[SeedExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SeedLoadError(
                    f"Invalid JSON on line {line_number} of {path}: {exc}"
                ) from exc

            missing = sorted(REQUIRED_FIELDS - payload.keys())
            if missing:
                joined = ", ".join(missing)
                raise SeedLoadError(
                    f"Missing required fields on line {line_number} of {path}: {joined}"
                )

            seeds.append(
                SeedExample(
                    seed_id=str(payload["seed_id"]),
                    task_type=str(payload["task_type"]),
                    intent_id=str(payload["intent_id"]),
                    text=str(payload["text"]),
                    variant_role=str(payload["variant_role"]),
                    facts=_ensure_string_list(payload.get("facts", []), "facts"),
                    constraints=_ensure_string_list(
                        payload.get("constraints", []), "constraints"
                    ),
                    risk_tags=_ensure_string_list(
                        payload.get("risk_tags", []), "risk_tags"
                    ),
                    source_note=str(payload.get("source_note", "")),
                )
            )

    return seeds


def _ensure_string_list(value: object, field_name: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise SeedLoadError(f"{field_name} must be a list of strings")
    return list(value)

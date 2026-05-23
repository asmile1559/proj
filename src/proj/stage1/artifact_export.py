from __future__ import annotations

from pathlib import Path


def export_pair_artifact(path: str | Path, payload: object) -> str:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - guarded by real backend usage
        raise RuntimeError(
            "torch is required to export raw artifacts. Install with `uv sync --extra real`."
        ) from exc

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)
    return str(destination)

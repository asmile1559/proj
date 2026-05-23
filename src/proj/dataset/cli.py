from __future__ import annotations

import argparse
import json
from pathlib import Path

from proj.dataset.builder import BuildConfig, build_pairs
from proj.dataset.schema import DatasetManifest
from proj.dataset.seed_loader import load_seeds
from proj.dataset.stats import summarize_pairs
from proj.dataset.validators import validate_pairs, validate_seeds
from proj.writer import write_json, write_jsonl

DEFAULT_SEED_FILE = Path("data/seeds/bootstrap_seeds.jsonl")
DEFAULT_OUTPUT_DIR = Path("data/generated/stage1_dataset")
DEFAULT_DATASET_NAME = "stage1_semantic_kv_dataset"


def register_commands(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    build_parser = subparsers.add_parser("build", help="Build Stage-1 pair dataset")
    build_parser.add_argument("--seed-file", type=Path, default=DEFAULT_SEED_FILE)
    build_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    build_parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    build_parser.add_argument("--semantic-far-per-seed", type=int, default=2)
    build_parser.set_defaults(handler=handle_build)

    validate_parser = subparsers.add_parser(
        "validate", help="Validate seeds and optionally generated pairs"
    )
    validate_parser.add_argument("--seed-file", type=Path, default=DEFAULT_SEED_FILE)
    validate_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    validate_parser.set_defaults(handler=handle_validate)

    stats_parser = subparsers.add_parser(
        "stats", help="Show category, task type, and split counts"
    )
    stats_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    stats_parser.set_defaults(handler=handle_stats)


def handle_build(args: argparse.Namespace) -> int:
    seeds = load_seeds(args.seed_file)
    validate_seeds(seeds)

    config = BuildConfig(semantic_far_per_seed=args.semantic_far_per_seed)
    pairs = build_pairs(seeds, config)
    validate_pairs(pairs)

    counts_by_category, counts_by_task_type, counts_by_split = summarize_pairs(pairs)
    manifest = DatasetManifest.create(
        dataset_name=args.dataset_name,
        seed_file=str(args.seed_file),
        seed_count=len(seeds),
        pair_count=len(pairs),
        semantic_far_per_seed=args.semantic_far_per_seed,
        counts_by_category=counts_by_category,
        counts_by_task_type=counts_by_task_type,
        counts_by_split=counts_by_split,
    )

    output_dir = args.output_dir
    write_jsonl(output_dir / "pairs.jsonl", [pair.to_dict() for pair in pairs])
    write_json(output_dir / "manifest.json", manifest.to_dict())

    print(
        f"Built dataset '{args.dataset_name}' with {len(seeds)} seeds and {len(pairs)} pairs at {output_dir}"
    )
    return 0


def handle_validate(args: argparse.Namespace) -> int:
    seeds = load_seeds(args.seed_file)
    validate_seeds(seeds)

    pairs_file = args.output_dir / "pairs.jsonl"
    if pairs_file.exists():
        pairs = _load_pair_dicts(pairs_file)
        expected_categories = {"exact_match", "semantic_near", "semantic_far"}
        seen_categories = {pair["category"] for pair in pairs}
        if not expected_categories.issubset(seen_categories):
            missing = ", ".join(sorted(expected_categories - seen_categories))
            raise ValueError(f"Generated dataset is missing categories: {missing}")
        print(
            f"Validated seeds ({len(seeds)}) and generated pairs ({len(pairs)}) successfully"
        )
    else:
        print(f"Validated seeds only ({len(seeds)}). No generated dataset found at {pairs_file}")
    return 0


def handle_stats(args: argparse.Namespace) -> int:
    manifest_path = args.output_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. Run `uv run proj build` first."
        )
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _load_pair_dicts(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records

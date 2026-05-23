from __future__ import annotations

from pathlib import Path

from proj.dataset.loader import PairFilter, load_pairs
from proj.stage1.analysis import AnalysisResult, analyze_stage1
from proj.stage1.config import Stage1ExperimentConfig
from proj.stage1.synthetic_replay import build_synthetic_replay_records
from proj.writer import write_jsonl


def generate_replay(config: Stage1ExperimentConfig) -> int:
    if config.backend == "synthetic":
        return _generate_synthetic_replay(config)
    if config.backend == "transformers":
        return _generate_transformers_replay(config)
    raise ValueError(f"Unsupported Stage-1 backend: {config.backend}")


def _generate_synthetic_replay(config: Stage1ExperimentConfig) -> int:
    pair_filter = PairFilter(
        categories=set(config.include_categories),
        splits=set(config.include_splits),
        task_types=set(config.include_task_types),
        risk_tags=set(config.include_risk_tags),
    )
    pairs = load_pairs(config.pairs_file, pair_filter=pair_filter)
    if config.max_pairs > 0:
        pairs = pairs[: config.max_pairs]
    replay_records = build_synthetic_replay_records(
        pairs,
        layer_count=config.layer_count,
        vector_size=config.vector_size,
    )
    destination = Path(config.replay_file)
    write_jsonl(destination, [record.to_dict() for record in replay_records])
    return len(replay_records)


def _generate_transformers_replay(config: Stage1ExperimentConfig) -> int:
    from proj.stage1.transformers_backend import generate_transformers_replay

    replay_records = generate_transformers_replay(config)
    destination = Path(config.replay_file)
    write_jsonl(destination, [record.to_dict() for record in replay_records])
    return len(replay_records)


def run_stage1_analysis(config: Stage1ExperimentConfig) -> AnalysisResult:
    pair_filter = PairFilter(
        categories=set(config.include_categories),
        splits=set(config.include_splits),
        task_types=set(config.include_task_types),
        risk_tags=set(config.include_risk_tags),
    )
    return analyze_stage1(
        pairs_file=config.pairs_file,
        replay_file=config.replay_file,
        output_dir=config.output_dir,
        pair_filter=pair_filter,
        max_pairs=config.max_pairs,
    )

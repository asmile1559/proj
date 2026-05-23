from __future__ import annotations

import argparse
from pathlib import Path

from proj.stage1.config import Stage1ExperimentConfig
from proj.stage1.runner import generate_replay, run_stage1_analysis

DEFAULT_STAGE1_CONFIG = Path("configs/stage1.synthetic.json")


def register_commands(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    replay_parser = subparsers.add_parser(
        "generate-replay", help="Generate Stage-1 replay artifacts from synthetic or real backends"
    )
    replay_parser.add_argument("--config", type=Path, default=DEFAULT_STAGE1_CONFIG)
    replay_parser.add_argument("--backend", choices=["synthetic", "transformers"])
    replay_parser.add_argument("--pairs-file", type=Path)
    replay_parser.add_argument("--replay-file", type=Path)
    replay_parser.add_argument("--layer-count", type=int)
    replay_parser.add_argument("--vector-size", type=int)
    replay_parser.add_argument("--model-name-or-path")
    replay_parser.add_argument("--tokenizer-name-or-path")
    replay_parser.add_argument("--device")
    replay_parser.add_argument("--torch-dtype")
    replay_parser.add_argument("--continuation-text")
    replay_parser.add_argument("--max-pairs", type=int)
    replay_parser.add_argument("--artifact-dir", type=Path)
    replay_parser.add_argument("--cache-dir", type=Path)
    replay_parser.add_argument("--collect-attentions", action="store_true")
    replay_parser.add_argument("--export-raw-artifacts", action="store_true")
    replay_parser.add_argument("--trust-remote-code", action="store_true")
    replay_parser.add_argument("--category", action="append", default=[])
    replay_parser.add_argument("--split", action="append", default=[])
    replay_parser.add_argument("--task-type", action="append", default=[])
    replay_parser.add_argument("--risk-tag", action="append", default=[])
    replay_parser.set_defaults(handler=handle_generate_replay)

    analyze_parser = subparsers.add_parser(
        "analyze-stage1", help="Run Stage-1 offline analysis on replay artifacts"
    )
    analyze_parser.add_argument("--config", type=Path, default=DEFAULT_STAGE1_CONFIG)
    analyze_parser.add_argument("--pairs-file", type=Path)
    analyze_parser.add_argument("--replay-file", type=Path)
    analyze_parser.add_argument("--output-dir", type=Path)
    analyze_parser.add_argument("--max-pairs", type=int)
    analyze_parser.add_argument("--category", action="append", default=[])
    analyze_parser.add_argument("--split", action="append", default=[])
    analyze_parser.add_argument("--task-type", action="append", default=[])
    analyze_parser.add_argument("--risk-tag", action="append", default=[])
    analyze_parser.set_defaults(handler=handle_analyze_stage1)


def handle_generate_replay(args: argparse.Namespace) -> int:
    config = resolve_stage1_config(args)
    record_count = generate_replay(config)
    print(
        f"Generated {record_count} replay records with backend={config.backend} at {config.replay_file} from pairs file {config.pairs_file}"
    )
    return 0


def handle_analyze_stage1(args: argparse.Namespace) -> int:
    config = resolve_stage1_config(args)
    result = run_stage1_analysis(config)
    print(
        f"Analyzed {result.summary['analyzed_pair_count']} pairs; report written to {config.output_dir}"
    )
    return 0


def resolve_stage1_config(args: argparse.Namespace) -> Stage1ExperimentConfig:
    config = Stage1ExperimentConfig.from_file(args.config)
    return Stage1ExperimentConfig(
        backend=str(getattr(args, "backend", None) or config.backend),
        pairs_file=str(getattr(args, "pairs_file", None) or config.pairs_file),
        replay_file=str(getattr(args, "replay_file", None) or config.replay_file),
        output_dir=str(getattr(args, "output_dir", None) or config.output_dir),
        include_categories=list(getattr(args, "category", None) or config.include_categories),
        include_splits=list(getattr(args, "split", None) or config.include_splits),
        include_task_types=list(getattr(args, "task_type", None) or config.include_task_types),
        include_risk_tags=list(getattr(args, "risk_tag", None) or config.include_risk_tags),
        layer_count=int(getattr(args, "layer_count", None) or config.layer_count),
        vector_size=int(getattr(args, "vector_size", None) or config.vector_size),
        model_name_or_path=str(
            getattr(args, "model_name_or_path", None) or config.model_name_or_path
        ),
        tokenizer_name_or_path=str(
            getattr(args, "tokenizer_name_or_path", None) or config.tokenizer_name_or_path
        ),
        device=str(getattr(args, "device", None) or config.device),
        torch_dtype=str(getattr(args, "torch_dtype", None) or config.torch_dtype),
        continuation_text=str(
            getattr(args, "continuation_text", None) or config.continuation_text
        ),
        max_pairs=int(getattr(args, "max_pairs", None) or config.max_pairs),
        collect_attentions=bool(
            getattr(args, "collect_attentions", False) or config.collect_attentions
        ),
        export_raw_artifacts=bool(
            getattr(args, "export_raw_artifacts", False) or config.export_raw_artifacts
        ),
        artifact_dir=str(getattr(args, "artifact_dir", None) or config.artifact_dir),
        trust_remote_code=bool(
            getattr(args, "trust_remote_code", False) or config.trust_remote_code
        ),
        cache_dir=str(getattr(args, "cache_dir", None) or config.cache_dir),
    )

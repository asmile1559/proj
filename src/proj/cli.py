from __future__ import annotations

import argparse
from typing import Sequence

from proj.dataset.cli import register_commands as register_dataset_commands
from proj.stage1.cli import register_commands as register_stage1_commands


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dataset building and Stage-1 experiment toolkit for semantic-matching KV cache reuse"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    register_dataset_commands(subparsers)
    register_stage1_commands(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())

# proj

This project supports two layers under `src/proj/`:

- `dataset/`: seed loading, pair construction, validation, dataset stats, and dataset CLI commands
- `stage1/`: Stage-1 replay generation and analysis, with both `synthetic` and `transformers` backends

Shared output helpers stay in `writer.py`, and the root `proj.cli` acts as a thin command router.

## Install modes

### Lightweight local mode

```bash
uv sync
```

This is enough for dataset generation, synthetic replay, and analysis.

### Real model mode

```bash
uv sync --extra real
```

This installs the real runtime stack:

- `torch`
- `transformers`
- `accelerate`

This is the recommended way to run the real Stage-1 backend on your K8s cluster.

## Package layout

```text
src/proj/
  cli.py
  writer.py
  dataset/
    cli.py
    schema.py
    seed_loader.py
    builder.py
    loader.py
    stats.py
    validators.py
  stage1/
    cli.py
    config.py
    replay_schema.py
    replay_loader.py
    tensor_summaries.py
    artifact_export.py
    metrics.py
    synthetic_replay.py
    transformers_backend.py
    analysis.py
    runner.py
```

## Dataset workflow

Build the Stage-1 q/c dataset:

```bash
uv run proj build
```

Validate or inspect it:

```bash
uv run proj validate
uv run proj stats
```

Outputs:

- `data/generated/stage1_dataset/pairs.jsonl`
- `data/generated/stage1_dataset/manifest.json`

## Stage-1 replay generation

### Synthetic backend

```bash
uv run proj generate-replay --config configs/stage1.synthetic.json
```

### Real Transformers backend

```bash
uv run proj generate-replay --config configs/stage1.transformers.json
```

You can also override config values directly:

```bash
uv run proj generate-replay \
  --config configs/stage1.transformers.json \
  --backend transformers \
  --model-name-or-path TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --device cuda \
  --torch-dtype bfloat16 \
  --max-pairs 8
```

## Stage-1 analysis

```bash
uv run proj analyze-stage1 --config configs/stage1.synthetic.json
```

Or for real replay output:

```bash
uv run proj analyze-stage1 --config configs/stage1.transformers.json
```

Outputs:

- `data/generated/stage1_replay/*.jsonl`
- `data/generated/stage1_analysis/**/pair_metrics.jsonl`
- `data/generated/stage1_analysis/**/summary.json`
- `data/generated/stage1_analysis/**/report.md`
- `data/generated/stage1_analysis/**/stage1_conclusion.md`
- `data/generated/stage1_analysis/**/kv_match_report.md`
- `data/generated/stage1_analysis/**/casebook_success_failure.md`
- `data/generated/stage1_analysis/**/failure_attribution_report.md`
- `data/generated/stage1_analysis/**/visualizations/*.png`
- `data/generated/stage1_analysis/**/visualizations/index.html`

## What the real backend extracts

For each q/c pair, the Transformers backend uses direct `model(..., use_cache=True, output_hidden_states=True, return_dict=True)` forward passes to export Stage-1-compatible replay data:

- per-layer summaries of q/c prompt KV cache
- baseline vs substituted continuation logits summaries
- baseline vs substituted hidden-state summaries
- optional attention summaries when `collect_attentions=true`
- optional raw artifact dumps via `export_raw_artifacts=true`

## Recommended K8s validation flow

1. Sync code to the cluster.
2. Install real dependencies with `uv sync --extra real`.
3. Build the dataset if needed: `uv run proj build`.
4. Run real replay export with `uv run proj generate-replay --config configs/stage1.transformers.json`.
5. Run analysis with `uv run proj analyze-stage1 --config configs/stage1.transformers.json`.
6. Return the generated `summary.json`, `report.md`, and any runtime errors so the implementation can be adjusted.

## Important note

Synthetic mode is still useful for pipeline sanity checks, but only the Transformers backend can produce real replay artifacts for your cluster validation.

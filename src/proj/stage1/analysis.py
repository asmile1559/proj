from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from proj.dataset.loader import PairFilter, load_pairs
from proj.dataset.schema import PairRecord
from proj.stage1.metrics import (
    cosine_similarity,
    l2_distance,
    mean,
    mean_absolute_difference,
    symmetric_kl_divergence,
    text_similarity,
)
from proj.stage1.p0_reports import write_p0_artifacts
from proj.stage1.replay_loader import load_replay_records
from proj.stage1.replay_schema import PairAnalysisRecord, PairReplayRecord
from proj.stage1.visualization import write_visualizations
from proj.writer import write_json, write_jsonl


@dataclass(frozen=True)
class AnalysisResult:
    pair_records: list[PairAnalysisRecord]
    summary: dict[str, Any]


def analyze_stage1(
    *,
    pairs_file: str | Path,
    replay_file: str | Path,
    output_dir: str | Path,
    pair_filter: PairFilter | None = None,
    max_pairs: int = 0,
) -> AnalysisResult:
    pairs = load_pairs(pairs_file, pair_filter=pair_filter)
    if max_pairs > 0:
        pairs = pairs[:max_pairs]
    replay_records = load_replay_records(replay_file)

    analysis_records: list[PairAnalysisRecord] = []
    for pair in pairs:
        replay = replay_records.get(pair.pair_id)
        if replay is None:
            continue
        analysis_records.append(_analyze_pair(pair, replay))

    summary = _build_summary(pairs, analysis_records, replay_records)
    destination = Path(output_dir)
    visualization_files = write_visualizations(destination, summary, analysis_records)
    p0_artifact_files = write_p0_artifacts(
        destination,
        selected_pairs=pairs,
        replay_records=replay_records,
        analysis_records=analysis_records,
        summary=summary,
    )
    summary["visualization_files"] = visualization_files
    summary["p0_artifact_files"] = p0_artifact_files
    write_jsonl(destination / "pair_metrics.jsonl", [item.to_dict() for item in analysis_records])
    write_json(destination / "summary.json", summary)
    write_report(destination / "report.md", summary)
    return AnalysisResult(pair_records=analysis_records, summary=summary)


def _analyze_pair(pair: PairRecord, replay: PairReplayRecord) -> PairAnalysisRecord:
    key_cosines = [cosine_similarity(layer.q_key, layer.c_key) for layer in replay.layers]
    value_cosines = [cosine_similarity(layer.q_value, layer.c_value) for layer in replay.layers]
    key_l2_values = [l2_distance(layer.q_key, layer.c_key) for layer in replay.layers]
    value_l2_values = [l2_distance(layer.q_value, layer.c_value) for layer in replay.layers]

    hidden_cos = cosine_similarity(replay.baseline_hidden, replay.substituted_hidden)
    attention_l1 = mean_absolute_difference(
        replay.baseline_attention, replay.substituted_attention
    )
    logits_kl = symmetric_kl_divergence(
        replay.baseline_logits, replay.substituted_logits
    )
    text_sim = text_similarity(replay.baseline_text, replay.substituted_text)
    substitution_score = _substitution_score(
        mean(key_cosines), mean(value_cosines), hidden_cos, attention_l1, logits_kl, text_sim
    )

    return PairAnalysisRecord(
        pair_id=pair.pair_id,
        category=pair.category.value,
        split=pair.split.value,
        task_type=pair.task_type,
        candidate_distance_label=pair.candidate_distance_label,
        provenance=replay.provenance,
        backend=replay.backend,
        model_name=replay.model_name,
        mean_key_cosine=mean(key_cosines),
        mean_value_cosine=mean(value_cosines),
        mean_key_l2=mean(key_l2_values),
        mean_value_l2=mean(value_l2_values),
        hidden_cosine=hidden_cos,
        attention_l1=attention_l1,
        logits_kl=logits_kl,
        text_similarity=text_sim,
        substitution_score=substitution_score,
    )


def _substitution_score(
    mean_key_cosine: float,
    mean_value_cosine: float,
    hidden_cosine: float,
    attention_l1: float,
    logits_kl: float,
    text_similarity_value: float,
) -> float:
    positive = mean([mean_key_cosine, mean_value_cosine, hidden_cosine, text_similarity_value])
    penalty = mean([min(1.0, attention_l1), min(1.0, logits_kl)])
    return max(0.0, min(1.0, positive - (penalty * 0.35)))


def _build_summary(
    selected_pairs: list[PairRecord],
    analysis_records: list[PairAnalysisRecord],
    replay_records: dict[str, PairReplayRecord],
) -> dict[str, Any]:
    by_category = _group_means(analysis_records, key_name="category")
    by_task_type = _group_means(analysis_records, key_name="task_type")
    by_split = _group_means(analysis_records, key_name="split")
    missing_replays = sorted(
        pair.pair_id for pair in selected_pairs if pair.pair_id not in replay_records
    )
    return {
        "selected_pair_count": len(selected_pairs),
        "analyzed_pair_count": len(analysis_records),
        "missing_replay_count": len(missing_replays),
        "missing_replay_pair_ids": missing_replays,
        "counts_by_category": dict(Counter(item.category for item in analysis_records)),
        "counts_by_task_type": dict(Counter(item.task_type for item in analysis_records)),
        "counts_by_split": dict(Counter(item.split for item in analysis_records)),
        "counts_by_backend": dict(Counter(item.backend for item in analysis_records)),
        "counts_by_provenance": dict(Counter(item.provenance for item in analysis_records)),
        "metrics_by_category": by_category,
        "metrics_by_task_type": by_task_type,
        "metrics_by_split": by_split,
    }


def _group_means(
    analysis_records: list[PairAnalysisRecord], *, key_name: str
) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[PairAnalysisRecord]] = defaultdict(list)
    for record in analysis_records:
        grouped[str(getattr(record, key_name))].append(record)

    summary: dict[str, dict[str, float]] = {}
    for key, group in sorted(grouped.items()):
        summary[key] = {
            "mean_key_cosine": mean([item.mean_key_cosine for item in group]),
            "mean_value_cosine": mean([item.mean_value_cosine for item in group]),
            "hidden_cosine": mean([item.hidden_cosine for item in group]),
            "attention_l1": mean([item.attention_l1 for item in group]),
            "logits_kl": mean([item.logits_kl for item in group]),
            "text_similarity": mean([item.text_similarity for item in group]),
            "substitution_score": mean([item.substitution_score for item in group]),
        }
    return summary


def write_report(path: str | Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Stage-1 Analysis Report",
        "",
        f"- Selected pairs: {summary['selected_pair_count']}",
        f"- Analyzed pairs: {summary['analyzed_pair_count']}",
        f"- Missing replay records: {summary['missing_replay_count']}",
        f"- Backends: {summary['counts_by_backend']}",
        f"- Provenance: {summary['counts_by_provenance']}",
        f"- Visualizations: {summary.get('visualization_files', [])}",
        f"- P0 artifacts: {summary.get('p0_artifact_files', [])}",
        "",
        "## Metrics by category",
        "",
    ]
    for category, metrics in summary["metrics_by_category"].items():
        lines.append(f"### {category}")
        lines.append("")
        for metric_name, metric_value in metrics.items():
            lines.append(f"- {metric_name}: {metric_value:.4f}")
        lines.append("")

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")

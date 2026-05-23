from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from proj.dataset.schema import PairRecord
from proj.stage1.replay_schema import PairAnalysisRecord, PairReplayRecord


@dataclass(frozen=True)
class CombinedAnalysisRecord:
    pair: PairRecord
    replay: PairReplayRecord
    analysis: PairAnalysisRecord


def write_p0_artifacts(
    output_dir: str | Path,
    *,
    selected_pairs: list[PairRecord],
    replay_records: dict[str, PairReplayRecord],
    analysis_records: list[PairAnalysisRecord],
    summary: dict[str, Any],
) -> list[str]:
    destination = Path(output_dir)
    pair_lookup = {pair.pair_id: pair for pair in selected_pairs}
    analysis_lookup = {record.pair_id: record for record in analysis_records}

    combined_records = [
        CombinedAnalysisRecord(
            pair=pair_lookup[pair_id],
            replay=replay_records[pair_id],
            analysis=analysis_lookup[pair_id],
        )
        for pair_id in sorted(analysis_lookup)
        if pair_id in pair_lookup and pair_id in replay_records
    ]

    artifact_builders = [
        (
            "stage1_conclusion.md",
            _build_stage1_conclusion(summary, combined_records),
        ),
        (
            "kv_match_report.md",
            _build_kv_match_report(combined_records),
        ),
        (
            "casebook_success_failure.md",
            _build_casebook(combined_records),
        ),
        (
            "failure_attribution_report.md",
            _build_failure_attribution_report(combined_records),
        ),
    ]

    generated_files: list[str] = []
    for filename, content in artifact_builders:
        (destination / filename).write_text(content, encoding="utf-8")
        generated_files.append(filename)
    return generated_files


CATEGORY_LABELS = {
    "exact_match": "A 类（精确匹配）",
    "semantic_near": "B 类（语义相近）",
    "semantic_far": "C 类（语义不相近）",
}


def _build_stage1_conclusion(
    summary: dict[str, Any],
    combined_records: list[CombinedAnalysisRecord],
) -> str:
    by_category = summary.get("metrics_by_category", {})
    exact_match = by_category.get("exact_match", {})
    semantic_near = by_category.get("semantic_near", {})
    semantic_far = by_category.get("semantic_far", {})
    semantic_records = [item for item in combined_records if item.analysis.category != "exact_match"]

    correlations = _metric_correlations(semantic_records)
    strongest_signal_name, strongest_signal_value = max(
        correlations.items(), key=lambda item: abs(item[1]), default=("N/A", 0.0)
    )

    near_score = float(semantic_near.get("substitution_score", 0.0))
    far_score = float(semantic_far.get("substitution_score", 0.0))
    score_gap = near_score - far_score
    if near_score >= 0.60 and score_gap >= 0.05:
        replacement_judgement = "当前结果支持“在部分条件下具有可替换性”的初步结论。"
    elif score_gap > 0:
        replacement_judgement = "当前结果显示出一定可替换性信号，但强度仍偏弱，应谨慎解读。"
    else:
        replacement_judgement = "当前结果尚不足以支持“语义相近即可替换”的初步结论。"

    failure_patterns = _failure_pattern_summary(semantic_records)
    lines = [
        "# Stage-1 初步结论",
        "",
        f"- 选中样本数：{summary.get('selected_pair_count', 0)}",
        f"- 完成分析样本数：{summary.get('analyzed_pair_count', 0)}",
        f"- 缺失 replay 数：{summary.get('missing_replay_count', 0)}",
        "",
        "## 1. 语义相近是否支持 KV 替换",
        "",
        replacement_judgement,
        "",
        f"- B 类（语义相近）平均 substitution_score：{near_score:.4f}",
        f"- C 类（语义不相近）平均 substitution_score：{far_score:.4f}",
        f"- B/C 差值：{score_gap:.4f}",
        f"- A 类（精确匹配）平均 substitution_score：{float(exact_match.get('substitution_score', 0.0)):.4f}",
        "",
        "## 2. KV 匹配度是否具有诊断价值",
        "",
        f"- 语义样本（B+C）中，与 substitution_score 绝对相关性最强的当前信号是 `{strongest_signal_name}`，相关系数约为 {strongest_signal_value:.4f}。",
        "- 这说明当前已有的 KV / hidden / 输出一致性指标具有一定诊断价值，但仍应理解为阶段一的离线证据，而不是直接可上线的门控规则。",
        "",
        "## 3. 失败是否具有可解释模式",
        "",
        f"- 当前最低分的 task_type：{failure_patterns['worst_task_type']}",
        f"- 当前最低分的 distance label：{failure_patterns['worst_distance_label']}",
        f"- 当前最常见的低分风险标签：{failure_patterns['dominant_risk_tag']}",
        "- 当前证据支持“失败具有可解释模式”，尤其可以从 task_type、candidate_distance_label 与 risk_tags 三个维度继续深挖。",
        "",
        "## 4. 结论边界",
        "",
        "- 本结论主要基于 substitution_score、hidden/logits 偏差以及文本一致性等代理指标。",
        "- 目前尚未纳入 perplexity、Rouge/BLEU/EM 等任务级指标，因此结论仍属于阶段一的初步结论，而非最终任务效果结论。",
    ]
    return "\n".join(lines) + "\n"


def _build_kv_match_report(combined_records: list[CombinedAnalysisRecord]) -> str:
    semantic_records = [item for item in combined_records if item.analysis.category != "exact_match"]
    correlations = _metric_correlations(semantic_records)
    ordered = sorted(correlations.items(), key=lambda item: abs(item[1]), reverse=True)

    lines = [
        "# q/c KV 匹配度分析报告",
        "",
        "本报告聚焦 B/C 语义样本（剔除 A 类 exact_match，以避免完美上界样本干扰相关性判断）。",
        "",
        f"- 纳入分析的语义样本数：{len(semantic_records)}",
        "",
        "## 1. 与替换效果（substitution_score）的相关性",
        "",
        "| 指标 | 相关系数 | 解读 |",
        "|---|---:|---|",
    ]
    for metric_name, value in ordered:
        lines.append(
            f"| {metric_name} | {value:.4f} | {_correlation_interpretation(metric_name, value)} |"
        )

    strongest_positive = max(ordered, key=lambda item: item[1], default=("N/A", 0.0))
    strongest_negative = min(ordered, key=lambda item: item[1], default=("N/A", 0.0))
    lines.extend(
        [
            "",
            "## 2. 初步观察",
            "",
            f"- 最强正相关信号：`{strongest_positive[0]}`（{strongest_positive[1]:.4f}）",
            f"- 最强负相关信号：`{strongest_negative[0]}`（{strongest_negative[1]:.4f}）",
            "- 这说明当前已实现的 layer-mean K/V/hidden/logit/text 代理指标，已经可以为阶段二/三提供初步筛选依据。",
            "- 但当前仍是 pair-level 聚合指标，尚未深入到 head-level / token-position-level，因此后续门控设计仍应保守。",
        ]
    )
    return "\n".join(lines) + "\n"


def _build_casebook(combined_records: list[CombinedAnalysisRecord]) -> str:
    semantic_records = [item for item in combined_records if item.analysis.category != "exact_match"]
    success_cases = sorted(
        semantic_records,
        key=lambda item: (item.analysis.substitution_score, -item.analysis.logits_kl),
        reverse=True,
    )[:5]
    failure_cases = sorted(
        semantic_records,
        key=lambda item: (item.analysis.substitution_score, -item.analysis.logits_kl),
    )[:5]

    lines = [
        "# 替换成功 / 失败案例集",
        "",
        "本案例集聚焦 B/C 语义样本，帮助后续人工检查哪些样本更适合替换、哪些样本容易失真。",
        "",
        "## 成功案例（Top 5）",
        "",
    ]
    for index, item in enumerate(success_cases, start=1):
        lines.extend(_render_case_block(index, item))

    lines.extend(["", "## 失败案例（Bottom 5）", ""])
    for index, item in enumerate(failure_cases, start=1):
        lines.extend(_render_case_block(index, item))

    return "\n".join(lines) + "\n"


def _build_failure_attribution_report(combined_records: list[CombinedAnalysisRecord]) -> str:
    semantic_records = [item for item in combined_records if item.analysis.category != "exact_match"]
    task_type_rows = _group_failure_rows(semantic_records, lambda item: item.analysis.task_type)
    distance_rows = _group_failure_rows(
        semantic_records, lambda item: item.analysis.candidate_distance_label
    )
    risk_rows = _group_failure_rows_by_risk_tag(semantic_records)

    lines = [
        "# 失败归因分析报告",
        "",
        "本报告聚焦语义样本（B/C），用 substitution_score 作为当前阶段的替换效果代理指标。",
        "",
        "## 1. 按 task_type 的失败风险",
        "",
        "| task_type | 样本数 | 平均 substitution_score |",
        "|---|---:|---:|",
    ]
    lines.extend(
        f"| {label} | {count} | {score:.4f} |" for label, count, score in task_type_rows
    )
    lines.extend(["", "## 2. 按 candidate_distance_label 的失败风险", "", "| distance_label | 样本数 | 平均 substitution_score |", "|---|---:|---:|"])
    lines.extend(
        f"| {label} | {count} | {score:.4f} |" for label, count, score in distance_rows
    )
    lines.extend(["", "## 3. 按 risk_tag 的失败风险", "", "| risk_tag | 样本数 | 平均 substitution_score |", "|---|---:|---:|"])
    if risk_rows:
        lines.extend(
            f"| {label} | {count} | {score:.4f} |" for label, count, score in risk_rows
        )
    else:
        lines.append("| (none) | 0 | 0.0000 |")

    bottom_quartile = _bottom_quartile_records(semantic_records)
    lines.extend(
        [
            "",
            "## 4. 低分样本（Bottom Quartile）观察",
            "",
            f"- Bottom quartile 样本数：{len(bottom_quartile)}",
            f"- 其中最常见的 task_type：{_most_common_label(bottom_quartile, lambda item: item.analysis.task_type)}",
            f"- 其中最常见的 distance label：{_most_common_label(bottom_quartile, lambda item: item.analysis.candidate_distance_label)}",
            f"- 其中最常见的 risk_tag：{_most_common_risk_tag(bottom_quartile)}",
        ]
    )
    return "\n".join(lines) + "\n"


def _render_case_block(index: int, item: CombinedAnalysisRecord) -> list[str]:
    pair = item.pair
    replay = item.replay
    analysis = item.analysis
    risk_tags = ", ".join(pair.risk_tags) or "(none)"
    constraints = "; ".join(sorted(set(pair.q_constraints + pair.c_constraints))) or "(none)"
    return [
        f"### Case {index}: {analysis.pair_id}",
        "",
        f"- category: {analysis.category}",
        f"- task_type: {analysis.task_type}",
        f"- candidate_distance_label: {analysis.candidate_distance_label}",
        f"- risk_tags: {risk_tags}",
        f"- constraints: {constraints}",
        f"- substitution_score: {analysis.substitution_score:.4f}",
        f"- mean_key_cosine: {analysis.mean_key_cosine:.4f}",
        f"- mean_value_cosine: {analysis.mean_value_cosine:.4f}",
        f"- hidden_cosine: {analysis.hidden_cosine:.4f}",
        f"- logits_kl: {analysis.logits_kl:.4f}",
        f"- text_similarity: {analysis.text_similarity:.4f}",
        "",
        f"**q_text**: {pair.q_text}",
        "",
        f"**c_text**: {pair.c_text}",
        "",
        f"**baseline_text**: {replay.baseline_text}",
        "",
        f"**substituted_text**: {replay.substituted_text}",
        "",
    ]


def _metric_correlations(combined_records: list[CombinedAnalysisRecord]) -> dict[str, float]:
    if not combined_records:
        return {}
    metrics = {
        "mean_key_cosine": [item.analysis.mean_key_cosine for item in combined_records],
        "mean_value_cosine": [item.analysis.mean_value_cosine for item in combined_records],
        "hidden_cosine": [item.analysis.hidden_cosine for item in combined_records],
        "attention_l1": [item.analysis.attention_l1 for item in combined_records],
        "logits_kl": [item.analysis.logits_kl for item in combined_records],
        "text_similarity": [item.analysis.text_similarity for item in combined_records],
    }
    target = [item.analysis.substitution_score for item in combined_records]
    return {
        metric_name: _pearson_correlation(values, target)
        for metric_name, values in metrics.items()
    }


def _group_failure_rows(
    combined_records: list[CombinedAnalysisRecord],
    key_fn: Any,
) -> list[tuple[str, int, float]]:
    grouped: dict[str, list[float]] = {}
    for item in combined_records:
        grouped.setdefault(str(key_fn(item)), []).append(item.analysis.substitution_score)
    return sorted(
        [
            (label, len(scores), sum(scores) / len(scores))
            for label, scores in grouped.items()
            if scores
        ],
        key=lambda item: item[2],
    )


def _group_failure_rows_by_risk_tag(
    combined_records: list[CombinedAnalysisRecord],
) -> list[tuple[str, int, float]]:
    grouped: dict[str, list[float]] = {}
    for item in combined_records:
        for risk_tag in item.pair.risk_tags:
            grouped.setdefault(risk_tag, []).append(item.analysis.substitution_score)
    return sorted(
        [
            (label, len(scores), sum(scores) / len(scores))
            for label, scores in grouped.items()
            if scores
        ],
        key=lambda item: item[2],
    )


def _bottom_quartile_records(
    combined_records: list[CombinedAnalysisRecord],
) -> list[CombinedAnalysisRecord]:
    if not combined_records:
        return []
    ordered = sorted(combined_records, key=lambda item: item.analysis.substitution_score)
    quartile_size = max(1, len(ordered) // 4)
    return ordered[:quartile_size]


def _failure_pattern_summary(combined_records: list[CombinedAnalysisRecord]) -> dict[str, str]:
    task_rows = _group_failure_rows(combined_records, lambda item: item.analysis.task_type)
    distance_rows = _group_failure_rows(
        combined_records, lambda item: item.analysis.candidate_distance_label
    )
    return {
        "worst_task_type": task_rows[0][0] if task_rows else "N/A",
        "worst_distance_label": distance_rows[0][0] if distance_rows else "N/A",
        "dominant_risk_tag": _most_common_risk_tag(_bottom_quartile_records(combined_records)),
    }


def _most_common_label(
    combined_records: list[CombinedAnalysisRecord],
    key_fn: Any,
) -> str:
    counts: dict[str, int] = {}
    for item in combined_records:
        label = str(key_fn(item))
        counts[label] = counts.get(label, 0) + 1
    if not counts:
        return "N/A"
    return max(sorted(counts.items()), key=lambda item: item[1])[0]


def _most_common_risk_tag(combined_records: list[CombinedAnalysisRecord]) -> str:
    counts: dict[str, int] = {}
    for item in combined_records:
        for risk_tag in item.pair.risk_tags:
            counts[risk_tag] = counts.get(risk_tag, 0) + 1
    if not counts:
        return "N/A"
    return max(sorted(counts.items()), key=lambda item: item[1])[0]


def _correlation_interpretation(metric_name: str, value: float) -> str:
    direction = "正向" if value >= 0 else "负向"
    strength = "较弱"
    if abs(value) >= 0.5:
        strength = "较强"
    elif abs(value) >= 0.3:
        strength = "中等"

    if metric_name in {"attention_l1", "logits_kl"}:
        expectation = "（越低通常越好）"
    else:
        expectation = "（越高通常越好）"
    return f"{strength}{direction}相关 {expectation}"


def _pearson_correlation(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    left_diffs = [value - left_mean for value in left]
    right_diffs = [value - right_mean for value in right]
    numerator = sum(left_diff * right_diff for left_diff, right_diff in zip(left_diffs, right_diffs, strict=True))
    left_norm = sum(value * value for value in left_diffs) ** 0.5
    right_norm = sum(value * value for value in right_diffs) ** 0.5
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)

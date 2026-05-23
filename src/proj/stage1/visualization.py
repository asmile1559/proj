from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from proj.stage1.replay_schema import PairAnalysisRecord

matplotlib.use("Agg")

PNG_DPI = 160
PRIMARY_METRICS = [
    ("mean_key_cosine", "Key cosine"),
    ("mean_value_cosine", "Value cosine"),
    ("hidden_cosine", "Hidden cosine"),
    ("text_similarity", "Text similarity"),
    ("substitution_score", "Substitution score"),
]
CORRELATION_METRICS = [
    ("mean_key_cosine", "Key cosine"),
    ("mean_value_cosine", "Value cosine"),
    ("hidden_cosine", "Hidden cosine"),
    ("attention_l1", "Attention L1"),
    ("logits_kl", "Logits KL"),
    ("text_similarity", "Text similarity"),
    ("substitution_score", "Substitution score"),
]
CATEGORY_COLORS = {
    "exact_match": "#2563eb",
    "semantic_near": "#16a34a",
    "semantic_far": "#ea580c",
}



def write_visualizations(
    output_dir: str | Path,
    summary: dict[str, Any],
    analysis_records: list[PairAnalysisRecord],
) -> list[str]:
    destination = Path(output_dir) / "visualizations"
    destination.mkdir(parents=True, exist_ok=True)

    chart_specs: list[tuple[str, str, str]] = []

    _write_category_metric_chart(
        destination / "category_quality_overview.png",
        groups=summary.get("metrics_by_category", {}),
    )
    chart_specs.append(
        (
            "category_quality_overview.png",
            "Category quality overview",
            "Grouped bar view of the main quality metrics for exact-match, semantic-near, and semantic-far pairs.",
        )
    )

    _write_score_bar_chart(
        destination / "substitution_score_by_task_type.png",
        title="Substitution score by task type",
        values={
            key: float(metrics["substitution_score"])
            for key, metrics in summary.get("metrics_by_task_type", {}).items()
        },
        x_axis_label="Substitution score",
    )
    chart_specs.append(
        (
            "substitution_score_by_task_type.png",
            "Substitution score by task type",
            "Ranks task types by the final substitution score to show which prompt families are most replacement-friendly.",
        )
    )

    _write_score_bar_chart(
        destination / "substitution_score_by_split.png",
        title="Substitution score by split",
        values={
            key: float(metrics["substitution_score"])
            for key, metrics in summary.get("metrics_by_split", {}).items()
        },
        x_axis_label="Substitution score",
    )
    chart_specs.append(
        (
            "substitution_score_by_split.png",
            "Substitution score by split",
            "Checks whether train, validation, and test behave consistently at the aggregate score level.",
        )
    )

    _write_distribution_chart(
        destination / "substitution_score_distribution_by_category.png",
        analysis_records=analysis_records,
    )
    chart_specs.append(
        (
            "substitution_score_distribution_by_category.png",
            "Substitution score distribution by category",
            "Shows how tightly each category clusters and whether category separation is robust beyond simple means.",
        )
    )

    _write_metric_heatmap(
        destination / "task_type_metric_heatmap.png",
        title="Task-type metric heatmap",
        groups=summary.get("metrics_by_task_type", {}),
        metrics=PRIMARY_METRICS,
        color_map="YlGnBu",
    )
    chart_specs.append(
        (
            "task_type_metric_heatmap.png",
            "Task-type metric heatmap",
            "Compact comparison of the main score-like metrics across task types, making pattern differences easier to spot.",
        )
    )

    _write_similarity_scatter(
        destination / "hidden_vs_text_similarity_scatter.png",
        analysis_records=analysis_records,
    )
    chart_specs.append(
        (
            "hidden_vs_text_similarity_scatter.png",
            "Hidden vs text similarity scatter",
            "Pair-level view of whether semantic categories separate cleanly when hidden-state similarity and text similarity are considered together.",
        )
    )

    _write_correlation_heatmap(
        destination / "metric_correlation_matrix.png",
        analysis_records=analysis_records,
    )
    chart_specs.append(
        (
            "metric_correlation_matrix.png",
            "Metric correlation matrix",
            "Shows which metrics move together and which ones capture distinct information in the Stage-1 analysis.",
        )
    )

    _write_index_html(destination / "index.html", summary, chart_specs)

    generated_files = [f"visualizations/{filename}" for filename, _, _ in chart_specs]
    generated_files.append("visualizations/index.html")
    return generated_files



def _write_category_metric_chart(path: Path, *, groups: dict[str, dict[str, float]]) -> None:
    if not groups:
        _write_empty_chart(path, "Category quality overview")
        return

    category_names = list(groups.keys())
    metric_names = [metric_name for metric_name, _ in PRIMARY_METRICS]
    metric_labels = [label for _, label in PRIMARY_METRICS]

    fig = Figure(figsize=(11, 6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()

    x_positions = list(range(len(category_names)))
    total_width = 0.82
    bar_width = total_width / len(metric_names)
    offsets = [
        (-total_width / 2) + (bar_width / 2) + (index * bar_width)
        for index in range(len(metric_names))
    ]
    colors = ["#2563eb", "#16a34a", "#ea580c", "#7c3aed", "#0891b2"]

    for metric_index, metric_name in enumerate(metric_names):
        values = [float(groups[category].get(metric_name, 0.0)) for category in category_names]
        positions = [value + offsets[metric_index] for value in x_positions]
        ax.bar(
            positions,
            values,
            width=bar_width * 0.92,
            label=metric_labels[metric_index],
            color=colors[metric_index],
        )

    ax.set_title("Category quality overview")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(category_names)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=False)

    fig.savefig(path, dpi=PNG_DPI)



def _write_score_bar_chart(
    path: Path,
    *,
    title: str,
    values: dict[str, float],
    x_axis_label: str,
) -> None:
    if not values:
        _write_empty_chart(path, title)
        return

    ordered_items = sorted(values.items(), key=lambda item: item[1], reverse=True)
    labels = [item[0] for item in ordered_items]
    scores = [float(item[1]) for item in ordered_items]

    fig_height = max(4.2, 1.1 + (0.7 * len(labels)))
    fig = Figure(figsize=(9, fig_height), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()

    y_positions = list(range(len(labels)))
    colors = ["#2563eb", "#0ea5e9", "#14b8a6", "#22c55e", "#84cc16", "#f59e0b"]
    ax.barh(
        y_positions,
        scores,
        color=[colors[index % len(colors)] for index in range(len(labels))],
    )
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0.0, max(1.0, max(scores) * 1.08))
    ax.set_xlabel(x_axis_label)
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for y_position, score in zip(y_positions, scores, strict=True):
        ax.text(score + 0.01, y_position, f"{score:.3f}", va="center", fontsize=9)

    fig.savefig(path, dpi=PNG_DPI)



def _write_distribution_chart(
    path: Path,
    *,
    analysis_records: list[PairAnalysisRecord],
) -> None:
    grouped_scores: dict[str, list[float]] = {}
    for record in analysis_records:
        grouped_scores.setdefault(record.category, []).append(float(record.substitution_score))

    if not grouped_scores:
        _write_empty_chart(path, "Substitution score distribution by category")
        return

    ordered_items = [(key, grouped_scores[key]) for key in sorted(grouped_scores)]
    labels = [item[0] for item in ordered_items]
    data = [item[1] for item in ordered_items]

    fig = Figure(figsize=(9, 5.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()

    boxplot = ax.boxplot(data, patch_artist=True, tick_labels=labels)
    colors = [CATEGORY_COLORS.get(label, "#7c3aed") for label in labels]
    for patch, color in zip(boxplot["boxes"], colors, strict=False):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    for median in boxplot["medians"]:
        median.set_color("#111827")
        median.set_linewidth(1.5)

    for index, values in enumerate(data, start=1):
        mean_value = sum(values) / len(values)
        ax.scatter(
            index,
            mean_value,
            color="#111827",
            s=30,
            zorder=3,
            label="Mean" if index == 1 else None,
        )

    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Substitution score")
    ax.set_title("Substitution score distribution by category")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=False)

    fig.savefig(path, dpi=PNG_DPI)



def _write_metric_heatmap(
    path: Path,
    *,
    title: str,
    groups: dict[str, dict[str, float]],
    metrics: list[tuple[str, str]],
    color_map: str,
) -> None:
    if not groups:
        _write_empty_chart(path, title)
        return

    column_names = list(groups.keys())
    row_labels = [label for _, label in metrics]
    matrix = [
        [float(groups[column_name].get(metric_name, 0.0)) for column_name in column_names]
        for metric_name, _ in metrics
    ]

    fig = Figure(figsize=(9.5, 4.8), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()

    image = ax.imshow(matrix, cmap=color_map, aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_title(title)
    ax.set_xticks(range(len(column_names)))
    ax.set_xticklabels(column_names, rotation=20, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)

    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            text_color = "white" if value > 0.55 else "#111827"
            ax.text(
                column_index,
                row_index,
                f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=9,
                color=text_color,
            )

    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.04, label="Score")
    fig.savefig(path, dpi=PNG_DPI)



def _write_similarity_scatter(
    path: Path,
    *,
    analysis_records: list[PairAnalysisRecord],
) -> None:
    if not analysis_records:
        _write_empty_chart(path, "Hidden vs text similarity scatter")
        return

    fig = Figure(figsize=(8.5, 6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()

    grouped: dict[str, list[PairAnalysisRecord]] = {}
    for record in analysis_records:
        grouped.setdefault(record.category, []).append(record)

    for category, records in sorted(grouped.items()):
        ax.scatter(
            [record.text_similarity for record in records],
            [record.hidden_cosine for record in records],
            s=36,
            alpha=0.7,
            color=CATEGORY_COLORS.get(category, "#7c3aed"),
            label=category,
            edgecolors="white",
            linewidths=0.4,
        )

    ax.set_title("Hidden vs text similarity scatter")
    ax.set_xlabel("Text similarity")
    ax.set_ylabel("Hidden-state cosine")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(min(0.0, min(record.hidden_cosine for record in analysis_records) - 0.02), 1.02)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False)

    fig.savefig(path, dpi=PNG_DPI)



def _write_correlation_heatmap(
    path: Path,
    *,
    analysis_records: list[PairAnalysisRecord],
) -> None:
    if not analysis_records:
        _write_empty_chart(path, "Metric correlation matrix")
        return

    metric_names = [metric_name for metric_name, _ in CORRELATION_METRICS]
    metric_labels = [label for _, label in CORRELATION_METRICS]
    matrix = [
        [
            _pearson_correlation(
                [float(getattr(record, left_metric)) for record in analysis_records],
                [float(getattr(record, right_metric)) for record in analysis_records],
            )
            for right_metric in metric_names
        ]
        for left_metric in metric_names
    ]

    fig = Figure(figsize=(8.6, 7), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()

    image = ax.imshow(matrix, cmap="coolwarm", aspect="auto", vmin=-1.0, vmax=1.0)
    ax.set_title("Metric correlation matrix")
    ax.set_xticks(range(len(metric_labels)))
    ax.set_xticklabels(metric_labels, rotation=35, ha="right")
    ax.set_yticks(range(len(metric_labels)))
    ax.set_yticklabels(metric_labels)

    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            text_color = "white" if abs(value) > 0.45 else "#111827"
            ax.text(
                column_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color=text_color,
            )

    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.04, label="Correlation")
    fig.savefig(path, dpi=PNG_DPI)



def _write_index_html(path: Path, summary: dict[str, Any], chart_specs: list[tuple[str, str, str]]) -> None:
    chart_cards = "\n".join(
        (
            "<div class=\"card\">"
            f"<h2>{escape(title)}</h2>"
            f"<p>{escape(description)}</p>"
            f"<img src=\"{escape(filename)}\" alt=\"{escape(title)}\" />"
            "</div>"
        )
        for filename, title, description in chart_specs
    )
    file_items = "\n".join(
        f'<li><a href="{escape(filename)}">{escape(filename)}</a></li>'
        for filename, _, _ in chart_specs
    )
    html = f"""<!DOCTYPE html>
<html lang=\"en\">
  <head>
    <meta charset=\"utf-8\" />
    <title>Stage-1 Visualizations</title>
    <style>
      body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 24px; line-height: 1.55; color: #111827; background: #f8fafc; }}
      h1, h2 {{ margin-bottom: 0.45rem; }}
      p, li {{ color: #374151; }}
      ul {{ padding-left: 1.25rem; }}
      .meta {{ color: #4b5563; margin-bottom: 1.2rem; }}
      .charts {{ display: grid; gap: 18px; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); }}
      .card {{ border: 1px solid #e5e7eb; border-radius: 12px; padding: 16px; background: white; box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04); }}
      img {{ width: 100%; height: auto; border-radius: 8px; background: white; }}
      code {{ background: #f3f4f6; padding: 0.1rem 0.3rem; border-radius: 4px; }}
    </style>
  </head>
  <body>
    <h1>Stage-1 Visualization Dashboard</h1>
    <p class=\"meta\">Selected pairs: {summary.get("selected_pair_count", 0)} · Analyzed pairs: {summary.get("analyzed_pair_count", 0)} · Missing replay records: {summary.get("missing_replay_count", 0)}</p>
    <p>This dashboard is generated by <code>uv run proj analyze-stage1</code> from the Stage-1 analysis summary and pair-level metrics. The v2 charts add pair-level and cross-metric views on top of the aggregate score plots.</p>
    <h2>Generated files</h2>
    <ul>{file_items}<li><a href=\"index.html\">index.html</a></li></ul>
    <div class=\"charts\">{chart_cards}</div>
  </body>
</html>
"""
    path.write_text(html, encoding="utf-8")



def _write_empty_chart(path: Path, title: str) -> None:
    fig = Figure(figsize=(8, 4), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.axis("off")
    ax.text(0.5, 0.5, "No data available", ha="center", va="center", fontsize=15)
    ax.set_title(title)
    fig.savefig(path, dpi=PNG_DPI)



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

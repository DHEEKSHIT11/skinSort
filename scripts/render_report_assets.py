"""Render lightweight SVG visuals from a model-pipeline report."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


def _svg_start(title: str, width: int = 900, height: int = 520) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="40" y="42" font-family="Arial, sans-serif" font-size="24" font-weight="700" fill="#172033">{html.escape(title)}</text>',
    ]


def _write(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines + ["</svg>"]) + "\n")


def model_comparison(report: dict, output: Path) -> None:
    candidates = report["model_1_severity"]["selection"]["candidates"]
    width, height = 900, 520
    lines = _svg_start("Candidate model selection score", width, height)
    left, top, chart_w, chart_h = 80, 90, 760, 340
    lines.append(f'<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" stroke="#556070"/>')
    max_score = max(item["selection_score"] for item in candidates) or 1
    bar_w = chart_w / max(len(candidates), 1) * 0.72
    for index, candidate in enumerate(candidates):
        score = candidate["selection_score"]
        x = left + index * chart_w / len(candidates) + (chart_w / len(candidates) - bar_w) / 2
        bar_h = score / max_score * chart_h
        y = top + chart_h - bar_h
        color = "#1d75b9" if index == 0 else "#a9c7db"
        lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="{color}"/>')
        label = candidate["model_family"].replace("_", " ")
        params = candidate.get("parameters", {})
        if params.get("max_leaf_nodes"):
            label += f"\nleaf {params['max_leaf_nodes']}"
        lines.append(f'<text x="{x + bar_w / 2:.1f}" y="{top + chart_h + 22}" text-anchor="middle" font-family="Arial" font-size="12" fill="#172033">{html.escape(label)}</text>')
        lines.append(f'<text x="{x + bar_w / 2:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-family="Arial" font-size="12" fill="#172033">{score:.3f}</text>')
    lines.append('<text x="40" y="490" font-family="Arial" font-size="12" fill="#556070">Score combines cross-validation quality and fairness disparity penalty. Highest score is selected.</text>')
    _write(output, lines)


def confusion_matrix(report: dict, output: Path) -> None:
    matrix = report["model_1_severity"]["confusion_matrix"]
    labels = report["model_1_severity"]["labels"]
    lines = _svg_start("Holdout confusion matrix", 700, 520)
    origin_x, origin_y, cell = 210, 110, 95
    max_value = max(max(row) for row in matrix) or 1
    lines.append('<text x="335" y="85" font-family="Arial" font-size="14" fill="#556070">Predicted label</text>')
    lines.append('<text x="70" y="285" transform="rotate(-90 70 285)" font-family="Arial" font-size="14" fill="#556070">True label</text>')
    for j, label in enumerate(labels):
        lines.append(f'<text x="{origin_x + j * cell + cell / 2}" y="100" text-anchor="middle" font-family="Arial" font-size="13" fill="#172033">{html.escape(label)}</text>')
    for i, label in enumerate(labels):
        lines.append(f'<text x="{origin_x - 18}" y="{origin_y + i * cell + cell / 2 + 5}" text-anchor="end" font-family="Arial" font-size="13" fill="#172033">{html.escape(label)}</text>')
        for j, value in enumerate(matrix[i]):
            intensity = int(235 - 160 * value / max_value)
            color = f'rgb({intensity},{intensity + 10},{255})'
            x, y = origin_x + j * cell, origin_y + i * cell
            lines.append(f'<rect x="{x}" y="{y}" width="{cell - 4}" height="{cell - 4}" fill="{color}" stroke="#ffffff"/>')
            lines.append(f'<text x="{x + cell / 2 - 2}" y="{y + cell / 2 + 7}" text-anchor="middle" font-family="Arial" font-size="22" fill="#172033">{value}</text>')
    _write(output, lines)


def fairness_slices(report: dict, output: Path) -> None:
    slices = report["model_1_fairness"]["slices_by_fitzpatrick"]
    items = [(key, value["macro_f1"], value["rows"]) for key, value in slices.items()]
    lines = _svg_start("Macro-F1 by Fitzpatrick slice", 900, 520)
    left, top, chart_w, chart_h = 90, 95, 750, 330
    lines.append(f'<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" stroke="#556070"/>')
    bar_w = chart_w / max(len(items), 1) * 0.65
    for index, (label, score, rows) in enumerate(items):
        x = left + index * chart_w / len(items) + (chart_w / len(items) - bar_w) / 2
        bar_h = score * chart_h
        y = top + chart_h - bar_h
        lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="#4b9c79"/>')
        lines.append(f'<text x="{x + bar_w / 2:.1f}" y="{top + chart_h + 22}" text-anchor="middle" font-family="Arial" font-size="12" fill="#172033">{html.escape(label)} (n={rows})</text>')
        lines.append(f'<text x="{x + bar_w / 2:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-family="Arial" font-size="12" fill="#172033">{score:.3f}</text>')
    lines.append('<text x="40" y="490" font-family="Arial" font-size="12" fill="#556070">Small slices are shown for auditability but should not be treated as stable estimates.</text>')
    _write(output, lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/assets"))
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    model_comparison(report, args.output_dir / "model_selection.svg")
    confusion_matrix(report, args.output_dir / "confusion_matrix.svg")
    fairness_slices(report, args.output_dir / "fairness_slices.svg")
    print(f"Wrote report assets to {args.output_dir}")


if __name__ == "__main__":
    main()

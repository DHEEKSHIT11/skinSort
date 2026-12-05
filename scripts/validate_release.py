"""Apply reproducible release gates to a trained model-pipeline report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_THRESHOLDS = {
    "holdout_balanced_accuracy": 0.55,
    "holdout_macro_f1": 0.55,
    "urgent_recall": 0.50,
    "fairness_balanced_accuracy": 0.35,
    "queue_rank_correlation": 0.85,
    "fairness_macro_f1_gap_max": 0.30,
}


def validate(report: dict, thresholds: dict[str, float] | None = None) -> list[str]:
    """Return release-gate failures; an empty list means the report passes."""
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    severity = report["model_1_severity"]
    queue = report["model_2_queue"]["metrics"]
    fairness = report.get("model_1_fairness", {})
    failures = []

    if severity["balanced_accuracy"] < thresholds["holdout_balanced_accuracy"]:
        failures.append("holdout balanced accuracy is below threshold")
    if severity["macro_f1"] < thresholds["holdout_macro_f1"]:
        failures.append("holdout macro F1 is below threshold")
    if severity["recall_by_class"].get("urgent", 0.0) < thresholds["urgent_recall"]:
        failures.append("urgent recall is below threshold")
    if fairness.get("balanced_accuracy", 0.0) < thresholds["fairness_balanced_accuracy"]:
        failures.append("fairness balanced accuracy is below threshold")
    if queue["rank_correlation_vs_prototype_policy"] < thresholds["queue_rank_correlation"]:
        failures.append("queue rank correlation is below threshold")
    gap = report.get("bias_checks", {}).get("fairness_macro_f1_gap", 1.0)
    if gap > thresholds["fairness_macro_f1_gap_max"]:
        failures.append("fairness macro-F1 gap is above threshold")
    if not report.get("reproducibility", {}).get("holdout_is_untouched_during_model_selection", False):
        failures.append("holdout was not confirmed as untouched during selection")
    if not report.get("model_1_severity", {}).get("selection", {}).get("candidates"):
        failures.append("candidate-model selection evidence is missing")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    failures = validate(report)
    if failures:
        print("RELEASE BLOCKED")
        for failure in failures:
            print(f"- {failure}")
        raise SystemExit(1)
    print("RELEASE GATES PASSED")


if __name__ == "__main__":
    main()

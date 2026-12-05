"""Monitor SkinSort predictions for data shift and model decay.

Exit codes:
  0 = healthy or not enough labels to judge decay
  2 = retraining recommended
  1 = invalid input/configuration
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Iterable


def _rows(path: Path) -> Iterable[dict]:
    if path.suffix.lower() == ".csv":
        yield from csv.DictReader(path.open(newline=""))
        return
    for line in path.read_text().splitlines():
        if line.strip():
            yield json.loads(line)


def _float(row: dict, key: str) -> float | None:
    value = row.get(key)
    if value in (None, ""):
        return None
    return float(value)


def _psi(actual: list[float], reference: list[float]) -> float:
    value = 0.0
    for observed, expected in zip(actual, reference):
        observed = max(observed, 1e-6)
        expected = max(expected, 1e-6)
        value += (observed - expected) * math.log(observed / expected)
    return value


def monitor(rows: list[dict], baseline: dict, config: dict) -> dict:
    if len(rows) < int(config["minimum_monitoring_rows"]):
        return {
            "status": "insufficient_data",
            "rows": len(rows),
            "retraining_recommended": False,
            "reason": "minimum_monitoring_rows_not_met",
        }
    values = [value for row in rows if (value := _float(row, "p_urgent")) is not None]
    if not values:
        raise ValueError("Monitoring input contains no p_urgent values")
    bins = baseline["bins"]
    counts = [0] * (len(bins) - 1)
    for value in values:
        if not 0 <= value <= 1:
            raise ValueError("p_urgent must be between 0 and 1")
        index = next((i for i in range(len(bins) - 2, -1, -1) if value >= bins[i]), 0)
        counts[min(index, len(counts) - 1)] += 1
    proportions = [count / len(values) for count in counts]
    psi = _psi(proportions, baseline["proportions"])
    labeled = []
    for row in rows:
        label = row.get("label_urgent")
        if label in (None, ""):
            continue
        predicted = row.get("urgent")
        if predicted in (None, ""):
            tau = _float(row, "tau") or 0.5
            predicted_bool = float(row["p_urgent"]) >= tau
        else:
            predicted_bool = str(predicted).strip().lower() in {"1", "true", "yes"}
        actual_bool = str(label).strip().lower() in {"1", "true", "yes"}
        labeled.append((predicted_bool, actual_bool))
    recall = None
    if labeled:
        positives = sum(actual for _, actual in labeled)
        recall = sum(predicted and actual for predicted, actual in labeled) / positives if positives else None
    drift_triggered = psi >= float(config["psi_threshold"])
    decay_triggered = (
        recall is not None
        and len(labeled) >= int(config["minimum_labeled_rows"])
        and recall < float(config["urgent_recall_floor"])
    )
    return {
        "status": "retrain_recommended" if drift_triggered or decay_triggered else "healthy",
        "rows": len(rows),
        "prediction_rows": len(values),
        "labeled_rows": len(labeled),
        "p_urgent_mean": sum(values) / len(values),
        "psi": psi,
        "urgent_recall": recall,
        "drift_triggered": drift_triggered,
        "decay_triggered": decay_triggered,
        "retraining_recommended": drift_triggered or decay_triggered,
        "thresholds": config,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/monitoring.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = monitor(
        list(_rows(args.predictions)),
        json.loads(args.baseline.read_text()),
        json.loads(args.config.read_text()),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(2 if result.get("retraining_recommended") else 0)


if __name__ == "__main__":
    main()

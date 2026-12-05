"""Create a versioned prediction-distribution baseline for SkinSort monitoring."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


DEFAULT_BINS = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.85, 1.0]


def read_values(path: Path) -> list[float]:
    if path.suffix.lower() == ".csv":
        rows = csv.DictReader(path.open(newline=""))
    else:
        rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    values = []
    for row in rows:
        if row.get("p_urgent") not in (None, ""):
            values.append(float(row["p_urgent"]))
    if not values:
        raise ValueError("No p_urgent values found")
    if any(not 0 <= value <= 1 for value in values):
        raise ValueError("p_urgent must be between 0 and 1")
    return values


def make_baseline(values: list[float], bins: list[float] | None = None) -> dict:
    bins = bins or DEFAULT_BINS
    counts = [0] * (len(bins) - 1)
    for value in values:
        index = next((i for i in range(len(bins) - 2, -1, -1) if value >= bins[i]), 0)
        counts[min(index, len(counts) - 1)] += 1
    total = len(values)
    return {
        "schema_version": 1,
        "feature": "p_urgent",
        "bins": bins,
        "proportions": [count / total for count in counts],
        "rows": total,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    baseline = make_baseline(read_values(args.predictions))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(baseline, indent=2) + "\n")
    print(f"Wrote monitoring baseline for {baseline['rows']} rows to {args.output}")


if __name__ == "__main__":
    main()

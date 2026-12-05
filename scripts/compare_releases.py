"""Rollback guard comparing a candidate report with the previous release."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def compare(previous: dict, candidate: dict, max_drop: float = 0.02) -> list[str]:
    checks = [
        ("balanced_accuracy", previous["model_1_severity"]["balanced_accuracy"], candidate["model_1_severity"]["balanced_accuracy"]),
        ("macro_f1", previous["model_1_severity"]["macro_f1"], candidate["model_1_severity"]["macro_f1"]),
        ("urgent_recall", previous["model_1_severity"]["recall_by_class"]["urgent"], candidate["model_1_severity"]["recall_by_class"]["urgent"]),
        ("queue_rank_correlation", previous["model_2_queue"]["metrics"]["rank_correlation_vs_prototype_policy"], candidate["model_2_queue"]["metrics"]["rank_correlation_vs_prototype_policy"]),
    ]
    return [
        f"{name} dropped from {old:.4f} to {new:.4f}"
        for name, old, new in checks
        if new < old - max_drop
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("previous", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--max-drop", type=float, default=0.02)
    args = parser.parse_args()
    failures = compare(
        json.loads(args.previous.read_text()),
        json.loads(args.candidate.read_text()),
        max_drop=args.max_drop,
    )
    if failures:
        print("ROLLBACK REQUIRED")
        for failure in failures:
            print(f"- {failure}")
        raise SystemExit(1)
    print("ROLLBACK GUARD PASSED")


if __name__ == "__main__":
    main()

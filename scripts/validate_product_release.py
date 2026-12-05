"""Validate the SkinSort product bundle and its held-out evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULTS = {
    "image_urgent_recall": 0.85,
    "image_urgent_auc": 0.90,
    "phone_urgent_recall": 0.85,
    "fairness_gap_max": 0.05,
    "calibration_error_max": 0.05,
}


def validate(root: Path, report: dict, thresholds: dict | None = None) -> list[str]:
    limits = {**DEFAULTS, **(thresholds or {})}
    required = [
        root / "artifacts/phone_fusion/backbone.pt",
        root / "artifacts/phone_fusion/fusion.pt",
        root / "artifacts/phone_fusion/params.yaml",
        root / "artifacts/phone_fusion/thresholds.json",
        root / "src/serving/api.py",
        root / "scripts/deploy_cloud_run.sh",
        root / ".github/workflows/deploy-cloud-run.yml",
        root / "scripts/monitor_model.py",
    ]
    failures = [f"missing required product file: {path}" for path in required if not path.is_file()]
    metrics = report.get("metrics", {})
    image = metrics.get("dermoscopy_test", {})
    phone = metrics.get("phone_test_deployed_group_thresholds", {})
    fairness = metrics.get("fairness_test", {})
    checks = [
        (image.get("urgent_recall", 0), limits["image_urgent_recall"], "image urgent recall"),
        (image.get("urgent_auc", 0), limits["image_urgent_auc"], "image urgent AUC"),
        (phone.get("urgent_recall", 0), limits["phone_urgent_recall"], "phone urgent recall"),
        (fairness.get("skin_tone_recall_gap_after_mitigation", 1), 0, "fairness gap"),
    ]
    for actual, minimum, name in checks[:3]:
        if actual < minimum:
            failures.append(f"{name} {actual:.3f} is below {minimum:.3f}")
    gap = fairness.get("skin_tone_recall_gap_after_mitigation", 1)
    if gap > limits["fairness_gap_max"]:
        failures.append(f"fairness gap {gap:.3f} is above {limits['fairness_gap_max']:.3f}")
    for key in ("calibration_error",):
        if image.get(key, 1) > limits["calibration_error_max"]:
            failures.append(f"image calibration error is above {limits['calibration_error_max']:.3f}")
        if phone.get(key, 1) > limits["calibration_error_max"]:
            failures.append(f"phone calibration error is above {limits['calibration_error_max']:.3f}")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--report", type=Path, default=Path("reports/full_dataset_metrics_2026-12-04.json"))
    args = parser.parse_args()
    failures = validate(args.root, json.loads(args.report.read_text()))
    if failures:
        print("PRODUCT RELEASE BLOCKED")
        for failure in failures:
            print(f"- {failure}")
        raise SystemExit(1)
    print("PRODUCT RELEASE GATES PASSED")


if __name__ == "__main__":
    main()

"""Train, select, validate, and audit the SkinSort two-stage model pipeline.

The severity metrics use the repository's held-out splits. Model 2 uses the
Model 2 against an explicit prototype scheduling policy because clinician-
approved ranking labels are not yet available. The report also contains model
selection, bias slices, sensitivity, and merged-pipeline metrics.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.inspection import permutation_importance

from src.models.queue_model import (
    pairwise_accuracy,
    policy_score,
    queue_features,
    rank_correlation,
    safety_adjusted_scores,
    train_queue_model,
)
from src.models.severity_baseline import (
    classification_metrics,
    image_feature_names,
    load_manifest_records,
    probability_rows,
    slice_metrics,
    train_model,
)


def run(
    manifest: Path,
    output: Path,
    seed: int = 42,
    model_output: Path | None = None,
    eval_manifest: Path | None = None,
    fairness_manifest: Path | None = None,
    tracking_file: Path | None = None,
) -> dict:
    """Train, select, audit, and evaluate the merged Model 1 -> Model 2 flow."""
    features, labels, _, _train_records = load_manifest_records(manifest)
    eval_features = eval_labels = eval_records = None
    if eval_manifest is not None:
        eval_features, eval_labels, _, eval_records = load_manifest_records(eval_manifest)
    fairness_features = fairness_labels = fairness_records = None
    if fairness_manifest is not None:
        fairness_features, fairness_labels, _, fairness_records = load_manifest_records(fairness_manifest)
    severity_result = train_model(
        features,
        labels,
        seed=seed,
        eval_features=eval_features,
        eval_labels=eval_labels,
        select_best=True,
        selection_fairness_features=fairness_features,
        selection_fairness_labels=fairness_labels,
        selection_fairness_groups=(
            [row.get("fitzpatrick") for row in fairness_records]
            if fairness_records is not None else None
        ),
    )
    if model_output is not None:
        model_output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(severity_result["model"], model_output)
    probabilities = probability_rows(severity_result)

    rng = np.random.default_rng(seed)
    train_probabilities = [{
        "routine": float(row[0]),
        "priority": float(row[1]),
        "urgent": float(row[2]),
    } for row in rng.dirichlet([2.5, 1.5, 1.0], size=5000)]
    train_wait = rng.uniform(0, 24 * 30, size=len(train_probabilities))
    train_earliest = rng.uniform(-24, 24 * 30, size=len(train_probabilities))
    train_window_length = rng.uniform(2, 24 * 30, size=len(train_probabilities))
    train_latest = train_earliest + train_window_length
    train_features = queue_features(
        train_probabilities,
        train_wait,
        train_latest,
        train_earliest,
    )
    train_targets = policy_score(train_features)
    queue_model = train_queue_model(train_features, train_targets, seed=seed)

    test_wait = rng.uniform(0, 24 * 30, size=len(probabilities))
    test_earliest = rng.uniform(-24, 24 * 30, size=len(probabilities))
    test_window_length = rng.uniform(2, 24 * 30, size=len(probabilities))
    test_latest = test_earliest + test_window_length
    test_features = queue_features(
        probabilities,
        test_wait,
        test_latest,
        test_earliest,
    )
    test_targets = policy_score(test_features)
    raw_predictions = queue_model.predict(test_features)
    test_predictions = safety_adjusted_scores(test_features, raw_predictions)
    if not all(np.isclose(sum(row.values()), 1.0, atol=1e-6) for row in probabilities):
        raise ValueError("Model 1 probabilities failed the Model 2 input contract")
    queue_metrics = {
        "train_rows": int(len(train_features)),
        "test_rows": int(len(test_features)),
        "pairwise_accuracy_vs_prototype_policy": pairwise_accuracy(
            test_predictions, test_targets, seed=seed
        ),
        "rank_correlation_vs_prototype_policy": rank_correlation(
            test_predictions, test_targets
        ),
    }

    report = {
        "iteration": "pipeline_v3",
        "pipeline_contract": {
            "model_1": "image -> severity probabilities",
            "model_2": "severity probabilities + wait time + appointment window -> queue score",
            "selection_metric": "0.45 balanced accuracy + 0.40 macro F1 + 0.15 urgent recall - 0.10 fairness macro-F1 gap",
        },
        "data": {
            "manifest": str(manifest),
            "rows": int(len(labels)),
            "label_counts": {label: int((labels == label).sum()) for label in sorted(set(labels))},
            "source": "repository frozen DVC processed images",
        },
        "model_1_severity": severity_result["metrics"],
        "model_2_queue": {
            "metrics": queue_metrics,
            "target_definition": "transparent prototype policy, not clinician labels",
            "features": [
                "p_routine", "p_priority", "p_urgent", "wait_hours",
                "hours_to_latest", "hours_to_earliest", "window_length_hours",
                "missing_deadline", "overdue", "not_eligible",
            ],
        },
        "merged_pipeline": {
            "model_1_probabilities_passed_to_model_2": True,
            "model_1_probability_rows": int(len(probabilities)),
            "model_2_queue_scores": int(len(test_predictions)),
            "urgent_safety_overrides": int((test_features[:, 2] >= 0.70).sum()),
        },
        "reproducibility": {
            "seed": seed,
            "feature_count": len(image_feature_names()),
            "feature_extractor": "64x64 RGB/HSV, spatial contrast, gradient orientation, histograms",
            "holdout_is_untouched_during_model_selection": True,
        },
    }
    if model_output is not None:
        report["model_1_severity"]["artifact"] = str(model_output)
    if eval_manifest is not None:
        report["data"]["evaluation_manifest"] = str(eval_manifest)
    if eval_records is not None:
        report["bias_checks"] = {
            "source_slices": slice_metrics(
                severity_result["test_labels"],
                severity_result["predictions"],
                [row.get("source") for row in eval_records],
            ),
            "protected_attribute": "fitzpatrick",
            "mitigation": "candidate selection penalizes macro-F1 disparity on the separate fairness split; protected attributes are not used as image features",
        }
    if fairness_manifest is not None:
        report.setdefault("bias_checks", {})
        fairness_probabilities = severity_result["model"].predict_proba(fairness_features)
        fairness_predictions = severity_result["model"].classes_[fairness_probabilities.argmax(axis=1)]
        report["data"]["fairness_manifest"] = str(fairness_manifest)
        report["model_1_fairness"] = {
            "rows": int(len(fairness_labels)),
            **classification_metrics(
                fairness_labels,
                fairness_predictions,
                fairness_probabilities,
                severity_result["model"].classes_,
            ),
            "slices_by_fitzpatrick": slice_metrics(
                fairness_labels,
                fairness_predictions,
                [row.get("fitzpatrick") for row in fairness_records],
            ),
        }
        fairness_slices = report["model_1_fairness"]["slices_by_fitzpatrick"]
        eligible_slices = [item["macro_f1"] for item in fairness_slices.values() if item["rows"] >= 10]
        report["bias_checks"]["fairness_macro_f1_gap"] = float(
            max(eligible_slices) - min(eligible_slices) if len(eligible_slices) >= 2 else 0.0
        )
    if eval_features is not None:
        importance = permutation_importance(
            severity_result["model"],
            eval_features,
            eval_labels,
            scoring="balanced_accuracy",
            n_repeats=5,
            random_state=seed,
            n_jobs=1,
        )
        names = image_feature_names()
        order = np.argsort(importance.importances_mean)[::-1][:15]
        report["sensitivity_analysis"] = {
            "method": "permutation importance on the untouched holdout",
            "scoring": "balanced_accuracy",
            "top_features": [
                {
                    "feature": names[index],
                    "importance_mean": float(importance.importances_mean[index]),
                    "importance_std": float(importance.importances_std[index]),
                }
                for index in order
            ],
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    if tracking_file is not None:
        tracking_file.parent.mkdir(parents=True, exist_ok=True)
        tracking_record = {
            "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "report": str(output),
            "artifact": str(model_output) if model_output is not None else None,
            "model_family": report["model_1_severity"]["model_family"],
            "holdout_balanced_accuracy": report["model_1_severity"]["balanced_accuracy"],
            "holdout_macro_f1": report["model_1_severity"]["macro_f1"],
            "fairness_macro_f1": report.get("model_1_fairness", {}).get("macro_f1"),
            "queue_rank_correlation": report["model_2_queue"]["metrics"]["rank_correlation_vs_prototype_policy"],
        }
        with tracking_file.open("a") as stream:
            stream.write(json.dumps(tracking_record) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/pipeline_metrics.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-output", type=Path, default=None)
    parser.add_argument("--eval-manifest", type=Path, default=None)
    parser.add_argument("--fairness-manifest", type=Path, default=None)
    parser.add_argument("--tracking-file", type=Path, default=None)
    args = parser.parse_args()
    report = run(
        args.manifest,
        args.output,
        seed=args.seed,
        model_output=args.model_output,
        eval_manifest=args.eval_manifest,
        fairness_manifest=args.fairness_manifest,
        tracking_file=args.tracking_file,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

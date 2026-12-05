"""Small, reproducible image-severity baseline for the SkinSort prototype."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SEVERITY_LABELS = ("routine", "priority", "urgent")
DEFAULT_CLASS_WEIGHT = {"routine": 1.0, "priority": 1.5, "urgent": 3.0}
DEFAULT_MODEL_FAMILY = "hist_gradient_boosting"


def image_features(path: str | Path) -> np.ndarray:
    """Extract lightweight color, texture, and spatial features.

    This remains CPU-only and deterministic, but v2 adds HSV statistics,
    local contrast, and coarse gradient orientation features to the original
    RGB summary. It is still a baseline, not a clinical image model.
    """
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB").resize((64, 64)), dtype=np.float32) / 255.0

    gray = array.mean(axis=2)
    vertical_edges = np.diff(gray, axis=0)
    horizontal_edges = np.diff(gray, axis=1)
    hsv = np.asarray(Image.fromarray((array * 255).astype(np.uint8)).convert("HSV"), dtype=np.float32) / 255.0
    features = [*array.mean(axis=(0, 1)), *array.std(axis=(0, 1))]
    features.extend([float(gray.mean()), float(gray.std())])
    features.extend([
        float(np.abs(vertical_edges).mean()),
        float(np.abs(horizontal_edges).mean()),
        float((vertical_edges ** 2).mean()),
        float((horizontal_edges ** 2).mean()),
    ])
    features.extend(np.percentile(array.reshape(-1, 3), [10, 25, 50, 75, 90], axis=0).ravel())
    features.extend(array.reshape(2, 32, 2, 32, 3).mean(axis=(1, 3)).ravel())
    features.extend([*hsv.mean(axis=(0, 1)), *hsv.std(axis=(0, 1))])
    features.extend(np.percentile(hsv.reshape(-1, 3), [10, 50, 90], axis=0).ravel())

    center = array[16:48, 16:48]
    border = np.concatenate([
        array[:16].reshape(-1, 3),
        array[48:].reshape(-1, 3),
        array[16:48, :16].reshape(-1, 3),
        array[16:48, 48:].reshape(-1, 3),
    ])
    features.extend((center.mean(axis=(0, 1)) - border.mean(axis=0)).tolist())
    features.extend((center.std(axis=(0, 1)) - border.std(axis=0)).tolist())

    vertical = vertical_edges[:, :-1]
    horizontal = horizontal_edges[:-1, :]
    magnitude = np.hypot(vertical, horizontal)
    orientation = (np.arctan2(vertical, horizontal) + np.pi) / (2 * np.pi)
    features.extend(np.histogram(orientation, bins=8, range=(0, 1), weights=magnitude)[0].tolist())
    for channel in range(3):
        features.extend(np.histogram(array[:, :, channel], bins=8, range=(0, 1), density=True)[0])
    return np.asarray(features, dtype=np.float32)


def image_feature_names() -> list[str]:
    """Return names aligned with :func:`image_features` for sensitivity reports."""
    names = [
        "rgb_mean_r", "rgb_mean_g", "rgb_mean_b",
        "rgb_std_r", "rgb_std_g", "rgb_std_b",
        "gray_mean", "gray_std",
        "vertical_edge_abs_mean", "horizontal_edge_abs_mean",
        "vertical_edge_energy", "horizontal_edge_energy",
    ]
    names.extend(f"rgb_p{percentile}_{channel}" for percentile in (10, 25, 50, 75, 90) for channel in "rgb")
    names.extend(f"rgb_spatial_{row}_{column}_{channel}" for row in range(2) for column in range(2) for channel in "rgb")
    names.extend(["hsv_mean_h", "hsv_mean_s", "hsv_mean_v", "hsv_std_h", "hsv_std_s", "hsv_std_v"])
    names.extend(f"hsv_p{percentile}_{channel}" for percentile in (10, 50, 90) for channel in "hsv")
    names.extend(f"center_border_mean_delta_{channel}" for channel in "rgb")
    names.extend(f"center_border_std_delta_{channel}" for channel in "rgb")
    names.extend(f"gradient_orientation_bin_{index}" for index in range(8))
    names.extend(f"rgb_hist_{channel}_{index}" for channel in "rgb" for index in range(8))
    return names


def load_manifest_records(
    path: str | Path,
) -> tuple[np.ndarray, np.ndarray, list[str], list[dict[str, Any]]]:
    """Load model features plus metadata retained for slicing and audits."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    features = np.vstack([image_features(row["path"]) for row in rows])
    labels = np.asarray([row["label"] for row in rows])
    identifiers = [row["image_id"] for row in rows]
    return features, labels, identifiers, rows


def load_manifest(path: str | Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load JSONL records produced by the ISIC sample downloader."""
    features, labels, identifiers, _ = load_manifest_records(path)
    return features, labels, identifiers


def _sample_weights(labels: np.ndarray, class_weight: dict[str, float] | str | None) -> np.ndarray | None:
    if class_weight is None:
        return None
    if class_weight == "balanced":
        values, counts = np.unique(labels, return_counts=True)
        weights = {value: len(labels) / (len(values) * count) for value, count in zip(values, counts)}
        return np.asarray([weights[value] for value in labels], dtype=np.float64)
    if isinstance(class_weight, dict):
        return np.asarray([class_weight.get(value, 1.0) for value in labels], dtype=np.float64)
    raise ValueError("class_weight must be None, 'balanced', or a label-to-weight mapping")


def _build_model(
    model_family: str,
    seed: int,
    class_weight: dict[str, float] | str | None,
    parameters: dict[str, Any] | None = None,
):
    parameters = dict(parameters or {})
    if model_family == "logistic":
        parameters.setdefault("max_iter", 2000)
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(random_state=seed, class_weight=class_weight, **parameters),
        )
    if model_family == "hist_gradient_boosting":
        parameters.setdefault("max_iter", 250)
        parameters.setdefault("learning_rate", 0.05)
        parameters.setdefault("max_leaf_nodes", 15)
        parameters.setdefault("l2_regularization", 1.0)
        return HistGradientBoostingClassifier(
            random_state=seed,
            **parameters,
        )
    if model_family == "extra_trees":
        parameters.setdefault("n_estimators", 300)
        parameters.setdefault("max_features", "sqrt")
        parameters.setdefault("min_samples_leaf", 2)
        return ExtraTreesClassifier(
            class_weight=class_weight,
            random_state=seed,
            n_jobs=1,
            **parameters,
        )
    raise ValueError("Unsupported model_family")


def _fit_model(
    model,
    model_family: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    class_weight: dict[str, float] | str | None,
):
    """Fit a candidate, using explicit sample weights where sklearn requires it."""
    if model_family in {"hist_gradient_boosting", "extra_trees"}:
        sample_weight = _sample_weights(train_y, class_weight)
        if sample_weight is not None:
            model.fit(train_x, train_y, sample_weight=sample_weight)
            return model
    model.fit(train_x, train_y)
    return model


def classification_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    classes: Iterable[str],
) -> dict[str, Any]:
    """Compute the severity metrics used for model selection and release gates."""
    classes = list(classes)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": _safe_balanced_accuracy(labels, predictions),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "log_loss": float(log_loss(labels, probabilities, labels=classes)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=classes).tolist(),
        "recall_by_class": {
            label: float(recall_score(labels, predictions, labels=[label], average="macro", zero_division=0))
            for label in classes
        },
    }


def _normalise_group(value: Any) -> str:
    """Convert JSON/CSV values such as 3.0 and NaN into stable slice labels."""
    if value is None or str(value).lower() in {"nan", "none", ""}:
        return "unknown"
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return str(value)


def _safe_balanced_accuracy(labels: np.ndarray, predictions: np.ndarray) -> float:
    """Compute balanced accuracy without warnings for sparse slices."""
    present_labels = np.unique(labels)
    recalls = [
        recall_score(labels, predictions, labels=[label], average="macro", zero_division=0)
        for label in present_labels
    ]
    return float(np.mean(recalls)) if recalls else 0.0


def slice_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    groups: Iterable[Any],
) -> dict[str, dict[str, Any]]:
    """Return performance and urgent-rate metrics for each metadata slice."""
    group_values = np.asarray([_normalise_group(value) for value in groups])
    output = {}
    for group in sorted(set(group_values)):
        mask = group_values == group
        group_labels = labels[mask]
        group_predictions = predictions[mask]
        output[group] = {
            "rows": int(mask.sum()),
            "accuracy": float(accuracy_score(group_labels, group_predictions)),
            "balanced_accuracy": _safe_balanced_accuracy(group_labels, group_predictions),
            "macro_f1": float(f1_score(group_labels, group_predictions, average="macro", zero_division=0)),
            "urgent_recall": float(
                recall_score(group_labels, group_predictions, labels=["urgent"], average="macro", zero_division=0)
            ),
            "predicted_urgent_rate": float(np.mean(group_predictions == "urgent")),
        }
    return output


def _fairness_gap(slice_report: dict[str, dict[str, Any]], metric: str = "macro_f1") -> float:
    eligible = [values[metric] for values in slice_report.values() if values["rows"] >= 10]
    return float(max(eligible) - min(eligible)) if len(eligible) >= 2 else 0.0


def candidate_configs() -> list[dict[str, Any]]:
    """Small, documented search space kept practical for CPU-only CI runs."""
    return [
        {"model_family": "hist_gradient_boosting", "parameters": {"max_iter": 150, "learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 1.0}},
        {"model_family": "hist_gradient_boosting", "parameters": {"max_iter": 250, "learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 1.0}},
        {"model_family": "hist_gradient_boosting", "parameters": {"max_iter": 300, "learning_rate": 0.03, "max_leaf_nodes": 15, "l2_regularization": 5.0}},
        {"model_family": "hist_gradient_boosting", "parameters": {"max_iter": 250, "learning_rate": 0.05, "max_leaf_nodes": 31, "l2_regularization": 1.0}},
        {"model_family": "extra_trees", "parameters": {"n_estimators": 250, "min_samples_leaf": 1, "max_features": "sqrt"}},
        {"model_family": "extra_trees", "parameters": {"n_estimators": 250, "min_samples_leaf": 2, "max_features": "sqrt"}},
        {"model_family": "logistic", "parameters": {}},
    ]


def select_model(
    features: np.ndarray,
    labels: np.ndarray,
    seed: int = 42,
    class_weight: dict[str, float] | str | None = DEFAULT_CLASS_WEIGHT,
    fairness_features: np.ndarray | None = None,
    fairness_labels: np.ndarray | None = None,
    fairness_groups: Iterable[Any] | None = None,
    folds: int = 3,
) -> dict[str, Any]:
    """Select a classifier using CV quality and a separate fairness slice.

    The final holdout is deliberately not used here. When fairness data is
    supplied, candidate selection gets a modest penalty for cross-slice macro
    F1 disparity, then the chosen model is evaluated on the untouched holdout.
    """
    if (fairness_features is None) != (fairness_labels is None):
        raise ValueError("fairness_features and fairness_labels must be provided together")
    if fairness_features is not None and fairness_groups is None:
        raise ValueError("fairness_groups are required when fairness data is supplied")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    candidates = []
    for config in candidate_configs():
        fold_metrics = []
        for train_idx, valid_idx in splitter.split(features, labels):
            model = _build_model(config["model_family"], seed, class_weight, config["parameters"])
            _fit_model(model, config["model_family"], features[train_idx], labels[train_idx], class_weight)
            probabilities = model.predict_proba(features[valid_idx])
            predictions = model.classes_[probabilities.argmax(axis=1)]
            fold_metrics.append(classification_metrics(labels[valid_idx], predictions, probabilities, model.classes_))
        cv_balanced_accuracy = float(np.mean([item["balanced_accuracy"] for item in fold_metrics]))
        cv_macro_f1 = float(np.mean([item["macro_f1"] for item in fold_metrics]))
        cv_urgent_recall = float(np.mean([item["recall_by_class"].get("urgent", 0.0) for item in fold_metrics]))
        cv_score = 0.45 * cv_balanced_accuracy + 0.40 * cv_macro_f1 + 0.15 * cv_urgent_recall

        full_model = _build_model(config["model_family"], seed, class_weight, config["parameters"])
        _fit_model(full_model, config["model_family"], features, labels, class_weight)
        fairness_report = None
        fairness_gap = 0.0
        if fairness_features is not None:
            fairness_probabilities = full_model.predict_proba(fairness_features)
            fairness_predictions = full_model.classes_[fairness_probabilities.argmax(axis=1)]
            fairness_report = slice_metrics(fairness_labels, fairness_predictions, fairness_groups)
            fairness_gap = _fairness_gap(fairness_report)
        selection_score = cv_score - 0.10 * fairness_gap
        candidates.append({
            "model_family": config["model_family"],
            "parameters": config["parameters"],
            "cv_balanced_accuracy": cv_balanced_accuracy,
            "cv_macro_f1": cv_macro_f1,
            "cv_urgent_recall": cv_urgent_recall,
            "cv_selection_score": cv_score,
            "fairness_macro_f1_gap": fairness_gap,
            "selection_score": float(selection_score),
            "fairness_slices": fairness_report,
            "model": full_model,
        })
    candidates.sort(key=lambda item: item["selection_score"], reverse=True)
    winner = candidates[0]
    return {
        "model": winner["model"],
        "selected": {key: value for key, value in winner.items() if key not in {"model", "fairness_slices"}},
        "candidates": [
            {key: value for key, value in item.items() if key not in {"model"}}
            for item in candidates
        ],
    }


def train_model(
    features: np.ndarray,
    labels: np.ndarray,
    seed: int = 42,
    test_size: float = 0.25,
    eval_features: np.ndarray | None = None,
    eval_labels: np.ndarray | None = None,
    class_weight: dict[str, float] | str | None = DEFAULT_CLASS_WEIGHT,
    model_family: str = DEFAULT_MODEL_FAMILY,
    select_best: bool = False,
    selection_fairness_features: np.ndarray | None = None,
    selection_fairness_labels: np.ndarray | None = None,
    selection_fairness_groups: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Train and evaluate a severity classifier on a holdout or fixed split."""
    if (eval_features is None) != (eval_labels is None):
        raise ValueError("eval_features and eval_labels must be provided together")
    if eval_features is None:
        train_x, test_x, train_y, test_y = train_test_split(
            features,
            labels,
            test_size=test_size,
            random_state=seed,
            stratify=labels,
        )
    else:
        train_x, train_y = features, labels
        test_x, test_y = eval_features, eval_labels
    selection = None
    if select_best:
        selection = select_model(
            train_x,
            train_y,
            seed=seed,
            class_weight=class_weight,
            fairness_features=selection_fairness_features,
            fairness_labels=selection_fairness_labels,
            fairness_groups=selection_fairness_groups,
        )
        model = selection["model"]
        model_family = selection["selected"]["model_family"]
    else:
        model = _build_model(model_family, seed, class_weight)
        _fit_model(model, model_family, train_x, train_y, class_weight)
    probabilities = model.predict_proba(test_x)
    predictions = model.classes_[probabilities.argmax(axis=1)]
    metric_values = classification_metrics(test_y, predictions, probabilities, model.classes_)
    metrics = {
        "train_rows": int(len(train_y)),
        "test_rows": int(len(test_y)),
        "labels": list(model.classes_),
        "model_family": model_family,
        "class_weight": class_weight,
        "class_counts_test": {
            label: int((test_y == label).sum()) for label in SEVERITY_LABELS
        },
        **metric_values,
    }
    if selection is not None:
        metrics["selection"] = {
            "selected": selection["selected"],
            "candidates": selection["candidates"],
        }
    return {
        "model": model,
        "metrics": metrics,
        "predictions": predictions,
        "test_features": test_x,
        "test_labels": test_y,
        "test_probabilities": probabilities,
    }


def probability_rows(model_result: dict[str, Any]) -> list[dict[str, float]]:
    """Convert sklearn probabilities to the Model 1 contract."""
    classes = list(model_result["model"].classes_)
    rows = []
    for values in model_result["test_probabilities"]:
        row = {label: 0.0 for label in SEVERITY_LABELS}
        row.update({label: float(value) for label, value in zip(classes, values)})
        rows.append(row)
    return rows

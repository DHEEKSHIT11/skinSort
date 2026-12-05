"""Model 2: repository-aligned, safety-aware review-queue policy.

The SkinSort repository does not train a second regressor from synthetic queue
labels. It learns severity probabilities in Model 1, then orders cases with
the transparent queue contract from ``configs/queue.yaml``. This module keeps
the old array-shaped helpers for prototype reports, but the returned model is
the deterministic policy used by production ranking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from src.queue.ranker import QueueRanker, RankingConfig


def queue_features(
    probabilities: Iterable[dict[str, float]],
    wait_hours: Iterable[float],
    hours_to_latest: Iterable[float | None],
    hours_to_earliest: Iterable[float | None] | None = None,
) -> np.ndarray:
    """Build the Model 2 feature contract from Model 1 probabilities.

    Relative times are measured from the ranking timestamp. ``None`` means
    that the patient did not specify that side of the appointment window.
    """
    probability_rows = list(probabilities)
    wait_rows = list(wait_hours)
    latest_rows = list(hours_to_latest)
    earliest_rows = list(hours_to_earliest) if hours_to_earliest is not None else [None] * len(probability_rows)
    if not (len(probability_rows) == len(wait_rows) == len(latest_rows) == len(earliest_rows)):
        raise ValueError("Queue inputs must have the same length")

    rows = []
    for probability, wait, latest, earliest in zip(
        probability_rows, wait_rows, latest_rows, earliest_rows
    ):
        latest_value = 0.0 if latest is None else float(latest)
        earliest_value = 0.0 if earliest is None else float(earliest)
        window_length = (
            max(float(latest) - float(earliest), 0.0)
            if latest is not None and earliest is not None
            else 0.0
        )
        rows.append([
            float(probability["routine"]),
            float(probability["priority"]),
            float(probability["urgent"]),
            float(wait),
            latest_value,
            earliest_value,
            window_length,
            float(latest is None),
            float(latest is not None and latest <= 0),
            float(earliest is not None and earliest > 0),
        ])
    return np.asarray(rows, dtype=np.float64)


def policy_score(features: np.ndarray, urgent_threshold: float = 0.70) -> np.ndarray:
    """Score the same transparent policy used by ``QueueRanker``.

    This is an operational score, not medical truth or a learned metric. It
    exists so the pipeline can audit deterministic ordering before clinician-
    approved queue labels are available.
    """
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 10:
        raise ValueError("Queue features must have shape (n, 10)")
    if not 0 < urgent_threshold <= 1:
        raise ValueError("urgent_threshold must be between 0 and 1")

    _routine, _priority, urgent, wait, latest, _earliest, window_length, missing_deadline, overdue, _not_eligible = values.T
    predicted = np.argmax(values[:, :3], axis=1)
    tier_base = np.choose(predicted, [0.0, 50.0, 100.0])
    tier_base = np.where(urgent >= urgent_threshold, 100.0, tier_base)
    severity = tier_base + 30.0 * urgent
    aging = 12.0 * np.maximum(wait, 0.0) / 24.0
    deadline_fraction = np.where(
        missing_deadline == 1,
        0.0,
        np.where(overdue == 1, 1.0, np.maximum(0.0, 1.0 - latest / 72.0)),
    )
    deadline = 25.0 * deadline_fraction
    window = np.where(window_length > 0, 10.0 * np.minimum(1.0, 72.0 / window_length), 0.0)
    safety = np.where(urgent >= urgent_threshold, 10000.0, 0.0)
    return severity + aging + deadline + window + safety


@dataclass(frozen=True)
class QueuePolicyModel:
    """Small deployable adapter around the repository queue policy."""

    config: RankingConfig

    def predict(self, features: np.ndarray) -> np.ndarray:
        return policy_score(features, urgent_threshold=self.config.urgent_threshold)


def train_queue_model(
    train_features: np.ndarray | None = None,
    train_targets: np.ndarray | None = None,
    seed: int = 42,
    config: RankingConfig | None = None,
) -> QueuePolicyModel:
    """Build Model 2 without fitting to synthetic labels.

    The unused arguments preserve compatibility with the earlier prototype.
    Once clinician-approved pairwise or outcome labels exist, this function is
    the seam where a learned ranker can be evaluated against this baseline.
    """
    del train_features, train_targets, seed
    return QueuePolicyModel(config=config or RankingConfig())


def safety_adjusted_scores(
    features: np.ndarray,
    predicted_scores: np.ndarray,
    urgent_threshold: float = 0.70,
) -> np.ndarray:
    """Reapply the urgent safety guard after any learned scorer."""
    if not 0 < urgent_threshold <= 1:
        raise ValueError("urgent_threshold must be between 0 and 1")
    features = np.asarray(features)
    return np.asarray(predicted_scores) + np.where(
        features[:, 2] >= urgent_threshold, 10000.0, 0.0
    )


def pairwise_accuracy(predicted: np.ndarray, target: np.ndarray, seed: int = 42) -> float:
    """Measure policy conformance on randomly sampled pairs."""
    if len(predicted) < 2:
        return 1.0
    rng = np.random.default_rng(seed)
    left = rng.integers(0, len(predicted), size=10000)
    right = rng.integers(0, len(predicted), size=10000)
    valid = left != right
    left, right = left[valid], right[valid]
    target_delta = target[left] - target[right]
    predicted_delta = predicted[left] - predicted[right]
    target_sign = np.sign(target_delta)
    predicted_sign = np.sign(predicted_delta)
    return float(np.mean((target_sign == predicted_sign) | (target_sign == 0)))


def rank_correlation(predicted: np.ndarray, target: np.ndarray) -> float:
    """Return Spearman-style rank correlation without requiring scipy."""
    predicted_ranks = np.argsort(np.argsort(predicted)).astype(float)
    target_ranks = np.argsort(np.argsort(target)).astype(float)
    if len(predicted) < 2:
        return 1.0
    return float(np.corrcoef(predicted_ranks, target_ranks)[0, 1])


__all__ = [
    "QueuePolicyModel",
    "QueueRanker",
    "RankingConfig",
    "pairwise_accuracy",
    "policy_score",
    "queue_features",
    "rank_correlation",
    "safety_adjusted_scores",
    "train_queue_model",
]

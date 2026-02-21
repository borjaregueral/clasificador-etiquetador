"""Utilities for conformal prediction in classification with diagnostics."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
from pathlib import Path
import json

import numpy as np


def build_prediction_set(probs_row: np.ndarray, classes: Sequence[str], cutoff: float) -> List[str]:
    return [classes[idx] for idx, prob in enumerate(probs_row) if prob >= cutoff]


def compute_nonconformity(probs: np.ndarray, true_labels: np.ndarray) -> np.ndarray:
    """Nonconformity score: 1 - model probability of the true label."""
    return 1.0 - probs[np.arange(len(true_labels)), true_labels]


def calibrate_conformal_threshold(
    probs: np.ndarray,
    true_labels: np.ndarray,
    alpha: float = 0.1,
    randomize: bool = False,
    random_state: int | None = None,
) -> Tuple[float, float, np.ndarray]:
    """Calibrate a conformal cutoff given calibration probabilities and true labels.

    Returns:
      - cutoff: probability threshold to build prediction sets (1 - q_hat)
      - q_hat: the nonconformity quantile used
      - nonconformity: array of nonconformity scores for diagnostics

    If randomize is True, a uniform randomization is applied within tied scores to
    provide valid finite-sample behavior; random_state makes this deterministic.
    """
    nonconformity = compute_nonconformity(probs, true_labels)
    sorted_scores = np.sort(nonconformity)
    n = len(sorted_scores)
    if n == 0:
        raise ValueError("Se necesita al menos un ejemplo para calibrar conformal.")

    idx = int(np.ceil((n + 1) * (1 - alpha))) - 1
    idx = int(np.clip(idx, 0, n - 1))

    if not randomize:
        q_hat = float(sorted_scores[idx])
    else:
        rng = np.random.RandomState(seed=random_state)
        lower = sorted_scores[idx - 1] if idx - 1 >= 0 else sorted_scores[0]
        upper = sorted_scores[idx]
        if upper == lower:
            # All tied: deterministic fallback
            q_hat = float(upper)
        else:
            u = float(rng.rand())
            q_hat = float(lower + u * (upper - lower))

    cutoff = float(1.0 - q_hat)
    return cutoff, q_hat, nonconformity


def compute_coverage(
    probs: np.ndarray,
    true_labels: np.ndarray,
    cutoff: float,
    classes: Sequence[str],
) -> float:
    hits = []
    for row, label_idx in zip(probs, true_labels):
        candidate_set = build_prediction_set(row, classes, cutoff)
        hits.append(classes[label_idx] in candidate_set)
    return float(np.mean(hits)) if hits else float("nan")


def compute_coverage_by_class(
    probs: np.ndarray,
    true_labels: np.ndarray,
    cutoff: float,
    classes: Sequence[str],
) -> Dict[str, float]:
    """Return coverage per class as a mapping label -> coverage (0-1) or nan if class has no examples."""
    counts = {c: 0 for c in classes}
    hits = {c: 0 for c in classes}
    for row, label_idx in zip(probs, true_labels):
        label = classes[label_idx]
        counts[label] += 1
        if label in build_prediction_set(row, classes, cutoff):
            hits[label] += 1
    coverage = {}
    for c in classes:
        coverage[c] = float(hits[c] / counts[c]) if counts[c] > 0 else float("nan")
    return coverage


def summarize_prediction_sets(
    probs: np.ndarray,
    classes: Sequence[str],
    cutoff: float,
) -> List[Dict[str, float]]:
    summaries = []
    for row in probs:
        prob_snapshot = {label: float(prob) for label, prob in zip(classes, row)}
        summaries.append(prob_snapshot)
    return summaries


def save_calibration_artifacts(path: Path, q_hat: float, nonconformity: np.ndarray) -> None:
    """Persist calibration diagnostics as JSON (nonconformity converted to list)."""
    payload = {"q_hat": float(q_hat), "nonconformity": [float(x) for x in nonconformity.tolist()]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

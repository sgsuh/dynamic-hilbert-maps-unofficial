"""Binary occupancy metrics; labels are +1 (occupied) and -1 (free)."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Return the area under the ROC curve, counting ties as one half."""
    positive = labels == 1
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = rankdata(scores)[positive].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def negative_log_loss(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Return the mean negative log-likelihood of the labels."""
    likelihood = np.where(labels == 1, probabilities, 1 - probabilities)
    return float(-np.log(np.maximum(likelihood, 1e-12)).mean())


def accuracy(labels: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5) -> float:
    """Return the fraction of correct labels; unknown space (0.5) counts as free."""
    return float(np.mean((probabilities > threshold) == (labels == 1)))


def f_measure(labels: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5) -> float:
    """Return the F1 score of the occupied class, 0 if there are no true positives."""
    predicted, actual = probabilities > threshold, labels == 1
    true_positive = np.sum(predicted & actual)
    if true_positive == 0:
        return 0.0
    return float(2 * true_positive / (predicted.sum() + actual.sum()))


def evaluate(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    return {
        "auc": auc(labels, probabilities),
        "nll": negative_log_loss(labels, probabilities),
        "accuracy": accuracy(labels, probabilities),
        "f_measure": f_measure(labels, probabilities),
    }

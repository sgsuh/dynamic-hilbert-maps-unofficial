"""Static Hilbert map with cluster-based hinges (Section II of the paper)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.special import expit

from dhm.clustering import Clusters, quick_means

HINGES_PER_CHUNK = 2000


@dataclass(frozen=True)
class StaticMapConfig:
    """Parameters of the static map; see ``configs/static_map.yaml``."""

    cluster_resolution: float
    inner_radius_ratio: float
    outer_radius_ratio: float
    min_points: int
    min_std: float
    kernel_cutoff: float
    lambda_1: float
    lambda_2: float
    learning_rate: float
    epochs: int
    batch_size: int

    def __post_init__(self) -> None:
        positive = (
            self.cluster_resolution,
            self.min_std,
            self.kernel_cutoff,
            self.learning_rate,
            self.batch_size,
        )
        if min(positive) <= 0 or min(self.lambda_1, self.lambda_2, self.epochs) < 0:
            raise ValueError("invalid static map parameters")

    @classmethod
    def from_yaml(cls, path: str | Path) -> StaticMapConfig:
        with open(path, encoding="utf-8") as file:
            return cls(**yaml.safe_load(file))


def gaussian_features(
    points: np.ndarray, means: np.ndarray, covariances: np.ndarray, cutoff: float
) -> csr_matrix:
    """Return the sparse (N, M) matrix of kernel values from Eqs. (2) and (3).

    Values at a Mahalanobis distance above ``cutoff`` are set to zero.
    """
    shape = (len(points), len(means))
    if 0 in shape:
        return csr_matrix(shape)
    # A point within the Mahalanobis cutoff is always within this Euclidean radius.
    radii = cutoff * np.sqrt(np.linalg.eigvalsh(covariances)[:, -1])
    precisions = np.linalg.inv(covariances)
    tree = cKDTree(points)
    values, rows, columns = [], [], []
    # Wide hinges have many candidate points, so only some hinges are held at once.
    for start in range(0, len(means), HINGES_PER_CHUNK):
        chunk = slice(start, start + HINGES_PER_CHUNK)
        neighbors = tree.query_ball_point(means[chunk], radii[chunk] * (1 + 1e-9))
        hinge = start + np.repeat(np.arange(len(neighbors)), [len(n) for n in neighbors])
        point = np.concatenate([np.asarray(n, dtype=int) for n in neighbors])
        offsets = points[point] - means[hinge]
        squared = np.einsum("ni,nij,nj->n", offsets, precisions[hinge], offsets)
        keep = squared <= cutoff**2
        values.append(np.exp(-0.5 * squared[keep]))
        rows.append(point[keep].astype(np.int32))
        columns.append(hinge[keep].astype(np.int32))
    indices = (np.concatenate(rows), np.concatenate(columns))
    return csr_matrix((np.concatenate(values), indices), shape=shape)


def objective(
    weights: np.ndarray, features: csr_matrix, labels: np.ndarray, l2: float, l1: float
) -> float:
    """Return the regularized logistic loss, Eq. (4) with its missing log restored."""
    losses = np.logaddexp(0, -labels * (features @ weights))
    return float(losses.sum() + l2 * weights @ weights + l1 * np.abs(weights).sum())


def stable_rate(features: csr_matrix, batch_size: int, n_batches: int = 3) -> float:
    """Estimate the largest learning rate that keeps gradient steps stable.

    The summed logistic loss of a batch has curvature at most a quarter of the
    largest eigenvalue of ``F^T F``. The rate is the inverse of that bound, using
    power iteration on the first few batches.
    """
    largest = 0.0
    for start in range(0, min(features.shape[0], n_batches * batch_size), batch_size):
        batch = features[start : start + batch_size]
        vector = np.ones(batch.shape[0])
        for _ in range(10):
            image = batch @ (batch.T @ vector)
            norm = np.linalg.norm(image)
            if norm == 0:
                break
            largest = max(largest, norm / np.linalg.norm(vector))
            vector = image / norm
    return np.inf if largest == 0 else 4 / largest


def _regularize(
    weights: np.ndarray, decay: np.ndarray | float, threshold: np.ndarray | float
) -> np.ndarray:
    """Scale the weights (L2), then move them toward zero by the threshold (L1)."""
    scaled = decay * weights
    return np.copysign(np.maximum(np.abs(scaled) - threshold, 0), scaled)


def train_sgd(
    features: csr_matrix,
    labels: np.ndarray,
    weights: np.ndarray,
    config: StaticMapConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Minimize :func:`objective` by mini-batch SGD, starting from ``weights``.

    Each step uses the summed gradient of its batch and the matching fraction of
    the regularizer. The L1 term is applied by soft thresholding, which gives
    exact zeros instead of oscillating around them. The learning rate is capped
    at the stability limit, which matters when many wide hinges overlap.

    A batch reaches few hinges, so the others are regularized later: the steps a
    hinge has missed are applied together when a batch next reaches it, and at the
    end of the epoch. The result is the same up to rounding.
    """
    weights = weights.astype(float).copy()
    n, size = len(labels), config.batch_size
    if n == 0:
        return weights
    n_batches = -(-n // size)
    rate = config.learning_rate
    for epoch in range(config.epochs):
        order = rng.permutation(n)
        shuffled, targets = features[order], labels[order]
        if epoch == 0:
            rate = min(rate, stable_rate(shuffled, size))
            # k steps of w -> soft(a w, b) equal soft(a^k w, b (1 + |a| + ... + |a|^(k-1))).
            step = rate * size / n
            decays = (1 - 2 * config.lambda_1 * step) ** np.arange(n_batches)
            sums = np.concatenate([[0], np.cumsum(np.abs(decays[:-1]))])
            thresholds = config.lambda_2 * step * sums
        pointers, row_lengths = shuffled.indptr, np.diff(shuffled.indptr)
        applied = np.zeros(len(weights), dtype=np.int32)  # regularization steps per hinge
        for index in range(n_batches):
            start, stop = index * size, min((index + 1) * size, n)
            y = targets[start:stop]
            entries = slice(pointers[start], pointers[stop])
            hinges, values = shuffled.indices[entries], shuffled.data[entries]
            # A hinge can be listed several times here, each time with the same result.
            missed = index - applied[hinges]
            current = _regularize(weights[hinges], decays[missed], thresholds[missed])
            weights[hinges] = current
            applied[hinges] = index
            rows = np.repeat(np.arange(len(y)), row_lengths[start:stop])
            scores = np.bincount(rows, values * current, minlength=len(y))
            residual = -y * expit(-y * scores)
            np.subtract.at(weights, hinges, rate * residual[rows] * values)
        # The last batch can be smaller, so its step is applied separately.
        missed = n_batches - 1 - applied
        weights = _regularize(weights, decays[missed], thresholds[missed])
        step = rate * len(y) / n
        weights = _regularize(weights, 1 - 2 * config.lambda_1 * step, config.lambda_2 * step)
    return weights


def extract_hinges(
    points: np.ndarray, labels: np.ndarray, config: StaticMapConfig, rng: np.random.Generator
) -> tuple[Clusters, np.ndarray]:
    """Cluster occupied (+1) and free (-1) points separately.

    Returns the clusters and a mask of those from occupied points, which come first.
    """
    if not np.isin(labels, (-1, 1)).all():
        raise ValueError("labels must be +1 (occupied) or -1 (free)")
    inner = config.inner_radius_ratio * config.cluster_resolution
    outer = config.outer_radius_ratio * config.cluster_resolution
    parts = [
        quick_means(points[labels == label], inner, outer, config.min_points, rng)
        for label in (1, -1)
    ]
    covariances = np.concatenate([part.covariances for part in parts])
    covariances = covariances + config.min_std**2 * np.eye(points.shape[1])
    clusters = Clusters(np.concatenate([part.means for part in parts]), covariances)
    return clusters, np.arange(len(clusters)) < len(parts[0])


@dataclass
class HilbertMap:
    """Hinged Gaussian features with a logistic regression classifier."""

    clusters: Clusters
    occupied: np.ndarray  # mask of the hinges extracted from occupied points
    weights: np.ndarray
    config: StaticMapConfig

    @classmethod
    def from_points(
        cls,
        points: np.ndarray,
        labels: np.ndarray,
        config: StaticMapConfig,
        rng: np.random.Generator,
    ) -> HilbertMap:
        """Extract hinges from the points, then train the classifier on them."""
        clusters, occupied = extract_hinges(points, labels, config, rng)
        result = cls(clusters, occupied, np.zeros(len(clusters)), config)
        result.fit(points, labels, rng)
        return result

    def features(self, points: np.ndarray) -> csr_matrix:
        return gaussian_features(
            points, self.clusters.means, self.clusters.covariances, self.config.kernel_cutoff
        )

    def fit(self, points: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> None:
        """Train the classifier, starting from the current weights."""
        self.weights = train_sgd(self.features(points), labels, self.weights, self.config, rng)

    def predict(self, points: np.ndarray) -> np.ndarray:
        """Return occupancy probabilities, Eq. (1); 0.5 where no hinge is near."""
        return expit(self.features(points) @ self.weights)

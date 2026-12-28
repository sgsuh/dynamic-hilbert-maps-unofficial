"""Static Hilbert map with cluster-based hinges (Section II of the paper)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from numba import njit
from scipy.sparse import csr_matrix
from scipy.special import expit

from dhm.clustering import Clusters, quick_means

PAIRS_PER_BLOCK = 2**16  # small enough for the arrays of a block to stay in the CPU cache
STABILITY_BATCHES = 3  # batches used to estimate the largest stable learning rate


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


def _enumerate(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the owner and the position of every item, for owners with these item counts."""
    owners = np.repeat(np.arange(len(counts)), counts)
    return owners, np.arange(len(owners)) - (np.cumsum(counts) - counts)[owners]


def _candidate_runs(
    points: np.ndarray, means: np.ndarray, extents: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Find the points that can lie in the boxes ``means`` +- ``extents``.

    Points are binned into square columns along the last axis and sorted within them,
    so the candidates of a hinge are one run of consecutive points per column. Returns
    the order of the points, and the hinge, start, and length of each run.
    """
    size = extents[:, :-1].max()
    origin = points.min(axis=0)
    cells = np.floor((points - origin)[:, :-1] / size).astype(np.int64)
    shape = cells.max(axis=0) + 1
    low = np.floor((means - extents - origin)[:, :-1] / size)
    high = np.floor((means + extents - origin)[:, :-1] / size)
    low, high = np.clip(low, 0, shape).astype(np.int64), np.clip(high, -1, shape - 1)
    widths = np.maximum(high.astype(np.int64) - low + 1, 0)

    columns = np.zeros(len(points), dtype=np.int64)
    hinges, reached = np.arange(len(means)), np.zeros(len(means), dtype=np.int64)
    for axis, count in enumerate(shape):
        columns = columns * count + cells[:, axis]
        owners, offsets = _enumerate(widths[hinges, axis])
        hinges = hinges[owners]
        reached = reached[owners] * count + low[hinges, axis] + offsets

    # One sorted key holds the column and the height; the columns are kept far apart.
    heights = points[:, -1] - origin[-1]
    span = 2 * (heights.max() + 1)
    keys = columns * span + heights
    order = np.argsort(keys)
    keys = keys[order]
    centers = means[:, -1] - origin[-1]
    margins = extents[:, -1] * (1 + 1e-9) + 4 * np.spacing(keys[-1] + span)
    bottom, top = np.clip([centers - margins, centers + margins], -span / 4, 3 * span / 4)
    starts = np.searchsorted(keys, reached * span + bottom[hinges])
    lengths = np.searchsorted(keys, reached * span + top[hinges], side="right") - starts
    found = lengths > 0
    return order, hinges[found], starts[found], lengths[found]


def gaussian_features(
    points: np.ndarray, means: np.ndarray, covariances: np.ndarray, cutoff: float
) -> csr_matrix:
    """Return the sparse (N, M) matrix of kernel values from Eqs. (2) and (3).

    Values at a Mahalanobis distance above ``cutoff`` are set to zero.
    """
    shape = (len(points), len(means))
    if 0 in shape:
        return csr_matrix(shape)
    dim = points.shape[1]
    # The box around the ellipsoid of all points within the Mahalanobis cutoff.
    extents = cutoff * np.sqrt(np.diagonal(covariances, axis1=1, axis2=2)) * (1 + 1e-9)
    precisions = np.linalg.inv(covariances).transpose(1, 2, 0).copy()
    coordinates, centers = points.T.copy(), means.T.copy()
    # Hinges of similar size share a grid, so that each reaches only a few columns.
    radii = extents[:, :-1].max(axis=1)
    levels = np.floor(2 * np.log2(radii / radii.min())).astype(int)
    values, rows, columns = [], [], []
    for level in np.unique(levels):
        members = np.flatnonzero(levels == level)
        order, hinges, starts, lengths = _candidate_runs(points, means[members], extents[members])
        hinges = members[hinges]
        blocks = np.cumsum(lengths) // PAIRS_PER_BLOCK
        for run in np.split(np.arange(len(hinges)), np.flatnonzero(np.diff(blocks)) + 1):
            owners, offsets = _enumerate(lengths[run])
            point = order[starts[run][owners] + offsets]
            hinge = hinges[run][owners]
            deltas = [coordinates[k][point] - centers[k][hinge] for k in range(dim)]
            squared = np.zeros(len(point))
            for k in range(dim):
                total = precisions[k, k][hinge] * deltas[k]
                for other in range(k + 1, dim):
                    total += 2 * precisions[k, other][hinge] * deltas[other]
                squared += total * deltas[k]
            keep = np.flatnonzero(squared <= cutoff**2)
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


def stable_rate(features: csr_matrix, batch_size: int) -> float:
    """Estimate the largest learning rate that keeps gradient steps stable.

    The summed logistic loss of a batch has curvature at most a quarter of the
    largest eigenvalue of ``F^T F``. The rate is the inverse of that bound, using
    power iteration on the first few batches.
    """
    largest = 0.0
    for start in range(0, min(features.shape[0], STABILITY_BATCHES * batch_size), batch_size):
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


@njit
def _regularize(weight: float, decay: float, threshold: float) -> float:
    """Scale a weight (L2), then move it toward zero by the threshold (L1)."""
    scaled = decay * weight
    return np.copysign(max(abs(scaled) - threshold, 0.0), scaled)


@njit
def _run_epoch(pointers, hinges, values, labels, order, weights, rate, size, l2, l1):
    """Update ``weights`` with the points in the given order, ``size`` at a time.

    The first three arguments are the arrays of the sparse feature matrix.
    """
    n = len(order)
    n_batches = (n + size - 1) // size
    # k steps of w -> soft(a w, b) equal soft(a^k w, b (1 + |a| + ... + |a|^(k-1))).
    step = rate * size / n
    decays, thresholds = np.ones(n_batches), np.zeros(n_batches)
    for k in range(1, n_batches):
        decays[k] = decays[k - 1] * (1 - 2 * l2 * step)
        thresholds[k] = thresholds[k - 1] + l1 * step * abs(decays[k - 1])
    applied = np.zeros(len(weights), dtype=np.int64)  # regularization steps per hinge
    residuals = np.empty(size)
    for index in range(n_batches):
        batch = order[index * size : (index + 1) * size]
        for k, point in enumerate(batch):
            score = 0.0
            for entry in range(pointers[point], pointers[point + 1]):
                hinge = hinges[entry]
                missed = index - applied[hinge]
                if missed > 0:
                    weights[hinge] = _regularize(weights[hinge], decays[missed], thresholds[missed])
                    applied[hinge] = index
                score += values[entry] * weights[hinge]
            residuals[k] = -labels[point] / (1 + np.exp(labels[point] * score))
        for k, point in enumerate(batch):
            for entry in range(pointers[point], pointers[point + 1]):
                weights[hinges[entry]] -= rate * residuals[k] * values[entry]
    # The last batch can be smaller, so its step is applied separately.
    step = rate * len(batch) / n
    for hinge in range(len(weights)):
        missed = n_batches - 1 - applied[hinge]
        weight = _regularize(weights[hinge], decays[missed], thresholds[missed])
        weights[hinge] = _regularize(weight, 1 - 2 * l2 * step, l1 * step)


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
    labels = labels.astype(float)
    n, size = len(labels), config.batch_size
    if n == 0:
        return weights
    rate = float(config.learning_rate)
    for epoch in range(config.epochs):
        order = rng.permutation(n)
        if epoch == 0:
            rate = min(rate, stable_rate(features[order[: STABILITY_BATCHES * size]], size))
        _run_epoch(
            features.indptr,
            features.indices,
            features.data,
            labels,
            order,
            weights,
            rate,
            size,
            float(config.lambda_1),
            float(config.lambda_2),
        )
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

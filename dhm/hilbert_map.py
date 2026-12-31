"""Static Hilbert map with cluster-based hinges (Section II of the paper)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from numba import njit
from scipy.sparse import csr_matrix
from scipy.special import expit

from dhm.clustering import Clusters, quick_means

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
    threads: int

    def __post_init__(self) -> None:
        positive = (
            self.cluster_resolution,
            self.min_std,
            self.kernel_cutoff,
            self.learning_rate,
            self.batch_size,
            self.threads,
        )
        if min(positive) <= 0 or min(self.lambda_1, self.lambda_2, self.epochs) < 0:
            raise ValueError("invalid static map parameters")

    @classmethod
    def from_yaml(cls, path: str | Path) -> StaticMapConfig:
        with open(path, encoding="utf-8") as file:
            return cls(**yaml.safe_load(file))


def _sort_into_columns(points: np.ndarray, size: float) -> tuple:
    """Sort 3D points into square columns along the last axis, and by height within them.

    Returns the order of the points, the first position of each column in this order,
    the number of columns along both horizontal axes, and their width. The width is at
    least ``size``, and larger if there would be many more columns than points.
    """
    offsets = (points - points.min(axis=0))[:, :2]
    while np.prod(np.floor(offsets.max(axis=0) / size) + 1) > 8 * len(points) + 64:
        size *= 2
    cells = np.floor(offsets / size).astype(np.int64)
    shape = cells.max(axis=0) + 1
    columns = cells[:, 0] * shape[1] + cells[:, 1]
    order = np.lexsort((points[:, 2], columns))
    starts = np.searchsorted(columns[order], np.arange(shape.prod() + 1))
    return order, starts, shape, size


@njit
def _cell_range(center: float, extent: float, size: float, count: int) -> tuple[int, int]:
    """Return the first cell in reach, and the one after the last."""
    # Clipped before the conversion, because far hinges can exceed the integers.
    low = min(max(np.floor((center - extent) / size), 0.0), float(count))
    high = min(max(np.floor((center + extent) / size) + 1, 0.0), float(count))
    return int(low), int(high)


@njit(nogil=True)
def _visit_pairs(
    first_hinge, last_hinge, points, orders, starts, first_starts, shapes, sizes, origin,
    means, precisions, extents, levels, limit, pointers, hinges, squared,
):  # fmt: skip
    """Find the points within the squared Mahalanobis distance ``limit`` of each hinge.

    Only hinges from ``first_hinge`` up to ``last_hinge`` (exclusive) are visited. The next
    six arguments describe the grid of each level, from :func:`_sort_into_columns`. If
    ``hinges`` is empty, the pairs of each point are only counted, in ``pointers``.
    Otherwise ``pointers`` holds the next free position of each point in ``hinges`` and
    ``squared``.
    """
    filling = len(hinges) > 0
    for hinge in range(first_hinge, last_hinge):
        level = levels[hinge]
        grid, size = points[level], sizes[level]
        x, y, z = means[hinge]
        reach_x, reach_y, reach_z = extents[hinge]
        # Written out for three dimensions, which is several times faster than loops.
        xx, yy, zz = precisions[hinge, 0, 0], precisions[hinge, 1, 1], precisions[hinge, 2, 2]
        xy, xz = 2 * precisions[hinge, 0, 1], 2 * precisions[hinge, 0, 2]
        yz = 2 * precisions[hinge, 1, 2]
        first_row, end_row = _cell_range(x - origin[0], reach_x, size, shapes[level, 0])
        first_cell, end_cell = _cell_range(y - origin[1], reach_y, size, shapes[level, 1])
        for row in range(first_row, end_row):
            row_start = first_starts[level] + row * shapes[level, 1]
            for column in range(row_start + first_cell, row_start + end_cell):
                position, stop = starts[column], starts[column + 1]
                end = stop
                while position < end:  # binary search for the first point above the bottom
                    middle = (position + end) // 2
                    if grid[middle, 2] < z - reach_z:
                        position = middle + 1
                    else:
                        end = middle
                while position < stop and grid[position, 2] <= z + reach_z:
                    dx, dy = grid[position, 0] - x, grid[position, 1] - y
                    dz = grid[position, 2] - z
                    distance = (
                        (xx * dx + xy * dy + xz * dz) * dx + (yy * dy + yz * dz) * dy + zz * dz * dz
                    )
                    if distance <= limit:
                        point = orders[level, position]
                        if filling:
                            hinges[pointers[point]] = hinge
                            squared[pointers[point]] = distance
                        pointers[point] += 1
                    position += 1


def gaussian_features(
    points: np.ndarray, means: np.ndarray, covariances: np.ndarray, cutoff: float, threads: int = 1
) -> csr_matrix:
    """Return the sparse (N, M) matrix of kernel values from Eqs. (2) and (3).

    Values at a Mahalanobis distance above ``cutoff`` are set to zero. The result does not
    depend on the number of ``threads``.
    """
    shape = (len(points), len(means))
    if 0 in shape:
        return csr_matrix(shape)
    # The box around the ellipsoid of all points within the Mahalanobis cutoff.
    extents = cutoff * np.sqrt(np.diagonal(covariances, axis1=1, axis2=2)) * (1 + 1e-9)
    precisions = np.linalg.inv(covariances)
    if points.shape[1] == 2:  # add a horizontal axis on which everything is zero
        points, means, extents = (np.insert(a, 1, 0.0, axis=1) for a in (points, means, extents))
        precisions = np.insert(np.insert(precisions, 1, 0.0, axis=1), 1, 0.0, axis=2)
    # Hinges of similar size share a grid, so that each reaches only a few columns.
    radii = extents[:, :2].max(axis=1)
    _, levels = np.unique(np.floor(2 * np.log2(radii / radii.min())), return_inverse=True)
    grids = [
        _sort_into_columns(points, radii[levels == level].max())
        for level in range(levels.max() + 1)
    ]
    orders, starts, shapes, sizes = zip(*grids, strict=True)
    orders = np.stack(orders)
    lengths = [len(part) for part in starts]
    arguments = (
        points[orders],
        orders,
        np.concatenate(starts),
        np.cumsum(lengths) - lengths,
        np.stack(shapes),
        np.array(sizes),
        points.min(axis=0),
        means,
        precisions,
        extents,
        levels,
        float(cutoff**2),
    )
    # Threads share the hinges in more parts than threads, because parts differ in effort.
    n_parts = 1 if threads == 1 else 4 * threads
    limits = np.linspace(0, len(means), n_parts + 1).astype(np.int64)
    # The first pass counts the pairs of each point, so that the second can put them in place.
    counts = np.zeros((n_parts, len(points)), dtype=np.int64)
    no_hinges, no_values = np.empty(0, dtype=np.int32), np.empty(0)

    def count_pairs(k: int) -> None:
        _visit_pairs(limits[k], limits[k + 1], *arguments, counts[k], no_hinges, no_values)

    def fill_pairs(k: int) -> None:
        _visit_pairs(limits[k], limits[k + 1], *arguments, places[k], hinges, values)

    def apply_kernel(k: int) -> None:
        part = values[value_limits[k] : value_limits[k + 1]]
        np.exp(np.multiply(part, -0.5, out=part), out=part)

    with ThreadPoolExecutor(threads) as pool:
        run = map if threads == 1 else pool.map
        list(run(count_pairs, range(n_parts)))
        pointers = np.concatenate([[0], np.cumsum(counts.sum(axis=0))])
        hinges, values = np.empty(pointers[-1], dtype=np.int32), np.empty(pointers[-1])
        if len(hinges) > 0:
            # Each part writes behind the earlier ones, so the entries of a row stay sorted.
            places = pointers[:-1] + np.cumsum(counts, axis=0) - counts
            list(run(fill_pairs, range(n_parts)))
            value_limits = np.linspace(0, len(values), n_parts + 1).astype(np.int64)
            list(run(apply_kernel, range(n_parts)))
    return csr_matrix((values, hinges, pointers), shape=shape)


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
            points,
            self.clusters.means,
            self.clusters.covariances,
            self.config.kernel_cutoff,
            self.config.threads,
        )

    def fit(self, points: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> None:
        """Train the classifier, starting from the current weights."""
        self.weights = train_sgd(self.features(points), labels, self.weights, self.config, rng)

    def predict(self, points: np.ndarray) -> np.ndarray:
        """Return occupancy probabilities, Eq. (1); 0.5 where no hinge is near."""
        return expit(self.features(points) @ self.weights)

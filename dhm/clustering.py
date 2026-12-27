"""Point cloud clustering (Section III-A of the paper)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Clusters:
    """Cluster means of shape (M, D) and covariances of shape (M, D, D)."""

    means: np.ndarray
    covariances: np.ndarray

    def __len__(self) -> int:
        return len(self.means)


def quick_means(
    points: np.ndarray,
    inner_radius: float,
    outer_radius: float,
    min_points: int,
    rng: np.random.Generator,
) -> Clusters:
    """Cluster points with Quick-Means (Guizilini & Ramos, Algorithm 1).

    Random seeds are drawn among the available points. Each seed forms a cluster
    from the available points within ``outer_radius``, then makes the points
    within ``inner_radius`` unavailable. Clusters with fewer than ``min_points``
    points are dropped. The covariance uses the unbiased estimator of the IJRR
    paper (Eq. 11) and is zero for single-point clusters.
    """
    if not 0 < inner_radius <= outer_radius:
        raise ValueError("radii must satisfy 0 < inner_radius <= outer_radius")
    if min_points < 1:
        raise ValueError("min_points must be at least 1")
    n, dim = points.shape
    if n == 0:
        return Clusters(np.empty((0, dim)), np.empty((0, dim, dim)))

    tree = cKDTree(points)
    available = np.ones(n, dtype=bool)
    means, covariances = [], []
    # Visiting a random permutation and skipping unavailable points is the same
    # as drawing uniformly among the available points at every iteration.
    for seed in rng.permutation(n):
        if not available[seed]:
            continue
        members = np.array(tree.query_ball_point(points[seed], outer_radius))
        members = members[available[members]]
        cluster = points[members]
        if len(cluster) >= min_points:
            mean = cluster.mean(axis=0)
            centered = cluster - mean
            means.append(mean)
            covariances.append(centered.T @ centered / max(len(cluster) - 1, 1))
        distances = np.linalg.norm(cluster - points[seed], axis=1)
        available[members[distances <= inner_radius]] = False
        available[seed] = False
    return Clusters(np.array(means).reshape(-1, dim), np.array(covariances).reshape(-1, dim, dim))

"""Point cloud clustering (Section III-A of the paper)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from dhm.groups import PointGroups


@dataclass(frozen=True)
class Clusters:
    """Cluster means of shape (M, D) and covariances of shape (M, D, D)."""

    means: np.ndarray
    covariances: np.ndarray

    def __len__(self) -> int:
        return len(self.means)


def _choose_seeds(first: np.ndarray, second: np.ndarray, n: int) -> np.ndarray:
    """Return a mask of the points that are not close to an earlier seed.

    Each pair ``first < second`` of close points is given by their turns. A point whose
    earlier neighbors are all ruled out is a seed, and it rules out its later neighbors.
    Repeating this decides all points after a few rounds.
    """
    undecided, seeds = np.ones(n, dtype=bool), np.zeros(n, dtype=bool)
    while undecided.any():
        found = undecided.copy()
        found[second] = False
        seeds |= found
        undecided &= ~found
        undecided[second[found[first]]] = False
        open_pairs = undecided[first] & undecided[second]
        first, second = first[open_pairs], second[open_pairs]
    return seeds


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

    All pairs of points within ``outer_radius`` are held in memory, so it should be small
    compared to the extent of the points.
    """
    if not 0 < inner_radius <= outer_radius:
        raise ValueError("radii must satisfy 0 < inner_radius <= outer_radius")
    if min_points < 1:
        raise ValueError("min_points must be at least 1")
    n, dim = points.shape
    if n == 0:
        return Clusters(np.empty((0, dim)), np.empty((0, dim, dim)))

    # Visiting a random permutation and skipping unavailable points is the same
    # as drawing uniformly among the available points at every iteration.
    # From here on, points are numbered by their turn in this permutation.
    order = rng.permutation(n)
    turns = np.empty(n, dtype=int)
    turns[order] = np.arange(n)
    tree = cKDTree(points)
    points = points[order]
    pairs = np.sort(turns[tree.query_pairs(outer_radius, output_type="ndarray")], axis=1)
    first, second = pairs.T
    inner = np.linalg.norm(points[first] - points[second], axis=1) <= inner_radius
    seeds = _choose_seeds(first[inner], second[inner], n)

    # The turn after which each point is unavailable: its own, or that of the first
    # seed within the inner radius.
    last_turn = np.arange(n)
    removing = inner & seeds[first]
    np.minimum.at(last_turn, second[removing], first[removing])
    # A seed's cluster holds the seed and later points only, since every earlier point
    # is unavailable by then.
    member = seeds[first] & (last_turn[second] >= first)
    owners = np.concatenate([np.flatnonzero(seeds), first[member]])
    members = np.concatenate([np.flatnonzero(seeds), second[member]])

    counts = np.bincount(owners, minlength=n)
    kept = np.flatnonzero(seeds & (counts >= min_points))
    if len(kept) == 0:
        return Clusters(np.empty((0, dim)), np.empty((0, dim, dim)))
    by_size = np.argsort(counts[kept], kind="stable")
    group = np.full(n, -1)
    group[kept[by_size]] = np.arange(len(kept))
    # Points are added in the order of the tree, because rounding depends on the order.
    in_tree = turns[tree.indices]
    place = np.empty(n, dtype=int)
    place[in_tree] = np.arange(n)
    keys = group[owners] * n + place[members]
    members = in_tree[np.sort(keys[keys >= 0]) % n]

    groups = PointGroups(counts[kept[by_size]])
    centers = groups.mean(points[members])
    centered = points[members] - centers[groups.owners]
    scatter = groups.products(centered, centered)
    means, covariances = np.empty_like(centers), np.empty_like(scatter)
    means[by_size] = centers
    covariances[by_size] = scatter / np.maximum(groups.sizes - 1, 1)[:, None, None]
    return Clusters(means, covariances)

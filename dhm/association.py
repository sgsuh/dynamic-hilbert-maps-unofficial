"""Object segmentation and association between frames (Section III-A and III-B)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

NO_OBJECT = -1
NO_MATCH = -1


def segment_objects(means: np.ndarray, link_distance: float, min_clusters: int) -> np.ndarray:
    """Group occupied clusters into objects (Algorithm 1 of the paper).

    Clusters closer than ``link_distance`` are neighbors, and every connected
    component is an object. Returns one object index per cluster, numbered from
    zero, or ``NO_OBJECT`` for components with fewer than ``min_clusters``.
    """
    n = len(means)
    if n == 0:
        return np.empty(0, dtype=int)
    pairs = cKDTree(means).query_pairs(link_distance, output_type="ndarray")
    distances = np.linalg.norm(means[pairs[:, 0]] - means[pairs[:, 1]], axis=1)
    pairs = pairs[distances < link_distance]  # the KD-tree also returns equality
    graph = csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    count, components = connected_components(graph, directed=False)
    kept = np.bincount(components, minlength=count) >= min_clusters
    numbers = np.where(kept, np.cumsum(kept) - 1, NO_OBJECT)
    return numbers[components]


@dataclass(frozen=True)
class Association:
    """Matches from the objects at ``t`` to the objects at ``t + 1``.

    ``target`` holds the matched object for each source object, or ``NO_MATCH``.
    ``distance`` is the smallest distance between their clusters. Several source
    objects may share a target, since Eq. (5) does not exclude it.
    """

    target: np.ndarray
    distance: np.ndarray

    def new_objects(self, n_targets: int) -> np.ndarray:
        """Return the target objects without a match, i.e. seen for the first time."""
        return np.setdiff1d(np.arange(n_targets), self.target)


def associate_objects(
    source_means: np.ndarray,
    source_objects: np.ndarray,
    target_means: np.ndarray,
    target_objects: np.ndarray,
    max_distance: float,
) -> Association:
    """Match every source object to the target with the closest cluster, Eq. (5)."""
    n_sources = source_objects.max(initial=NO_OBJECT) + 1
    target = np.full(n_sources, NO_MATCH)
    distance = np.full(n_sources, np.inf)
    valid = target_objects != NO_OBJECT
    if n_sources == 0 or not valid.any():
        return Association(target, distance)
    nearest, index = cKDTree(target_means[valid]).query(source_means)
    candidates = target_objects[valid][index]
    for source in range(n_sources):
        members = np.flatnonzero(source_objects == source)
        best = members[nearest[members].argmin()]
        distance[source] = nearest[best]
        if nearest[best] <= max_distance:
            target[source] = candidates[best]
    return Association(target, distance)


def group_objects(forward: Association, backward: Association) -> tuple[np.ndarray, np.ndarray]:
    """Group objects that are connected by matches in either direction.

    ``forward`` matches the objects at ``t`` to those at ``t + 1``, and ``backward``
    the reverse. If an object is split differently in the two frames, all of its
    parts end up in one group. Returns the group of every source and target object.
    This is not in the paper.
    """
    n_sources, n_targets = len(forward.target), len(backward.target)
    sources = np.flatnonzero(forward.target != NO_MATCH)
    targets = np.flatnonzero(backward.target != NO_MATCH)
    rows = np.concatenate([sources, backward.target[targets]])
    columns = n_sources + np.concatenate([forward.target[sources], targets])
    size = n_sources + n_targets
    graph = csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(size, size))
    groups = connected_components(graph, directed=False)[1]
    return groups[:n_sources], groups[n_sources:]


def contradicted(
    means: np.ndarray, occupied: np.ndarray, free: np.ndarray, radius: float
) -> np.ndarray:
    """Return a mask of clusters whose location is free in another frame.

    That is the case if a free cluster of the other frame lies within ``radius``,
    but no occupied one. Hidden locations have neither and are not contradicted.
    """
    if len(means) == 0 or len(free) == 0:
        return np.zeros(len(means), dtype=bool)
    is_free = cKDTree(free).query(means)[0] < radius
    if len(occupied) == 0:
        return is_free
    return is_free & (cKDTree(occupied).query(means)[0] > radius)

"""Rigid registration with sparse ICP (Section III-B of the paper).

The alignment step minimizes the sum of ``||R x_i + t - y_i||^p``. With ``p = 1``
this is the objective printed in Eqs. (6) and (7). It is solved with the
alternating direction method of multipliers (ADMM), derived here from that
objective.

Many small objects are aligned at once, with their points in one array. The motion of
an object with only a few clusters can depend on rounding, because ICP may settle on
different pairs. The operations are therefore the same, in the same order, as if each
object was aligned alone, and the results do not depend on the other objects.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class IcpConfig:
    """Parameters of sparse ICP; see ``configs/motion.yaml``."""

    initialization: str
    p: float
    penalty: float
    max_iterations: int
    admm_iterations: int
    tolerance: float

    def __post_init__(self) -> None:
        if self.initialization not in ("centroid", "identity"):
            raise ValueError("initialization must be 'centroid' or 'identity'")
        if not 0 < self.p <= 1:
            raise ValueError("p must be in (0, 1]")
        if min(self.penalty, self.max_iterations, self.admm_iterations, self.tolerance) <= 0:
            raise ValueError("ICP parameters must be positive")


@dataclass(frozen=True)
class RigidTransform:
    """Transform ``x -> R x + t`` in world coordinates."""

    rotation: np.ndarray
    translation: np.ndarray

    @classmethod
    def identity(cls, dim: int) -> RigidTransform:
        return cls(np.eye(dim), np.zeros(dim))

    def apply(self, points: np.ndarray) -> np.ndarray:
        return points @ self.rotation.T + self.translation

    def displacement(self, point: np.ndarray) -> np.ndarray:
        """Return how far a point moves.

        Unlike ``translation``, this does not depend on the world origin.
        """
        return self.apply(point) - point

    @property
    def yaw(self) -> float:
        """Rotation about the vertical axis, in radians."""
        return float(np.arctan2(self.rotation[1, 0], self.rotation[0, 0]))


class PointGroups:
    """Consecutive groups of rows in an array of points, one group per object.

    Matrix products are computed together for neighboring groups of equal size, so
    sorting the groups by size saves time.
    """

    def __init__(self, sizes: np.ndarray) -> None:
        self.sizes = np.asarray(sizes)
        if len(self.sizes) == 0 or self.sizes.min() == 0:
            raise ValueError("point sets must be non-empty")
        self.starts = np.cumsum(self.sizes) - self.sizes
        self.owners = np.repeat(np.arange(len(self.sizes)), self.sizes)
        bounds = np.flatnonzero(np.diff(self.sizes)) + 1
        self._blocks = []  # groups, rows, and shape of each run of equal sizes
        for first, last in zip([0, *bounds], [*bounds, len(self.sizes)], strict=True):
            start, size = self.starts[first], self.sizes[first]
            rows = slice(start, start + (last - first) * size)
            self._blocks.append((slice(first, last), rows, (last - first, size, -1)))

    def mean(self, points: np.ndarray) -> np.ndarray:
        # bincount adds in order, as np.mean does for the rows of one group; reduceat does not.
        sums = [np.bincount(self.owners, column) for column in points.T]
        return np.stack(sums, axis=1) / self.sizes[:, None]

    def products(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Return ``left.T @ right`` for every group."""
        result = np.empty((len(self.sizes), left.shape[1], right.shape[1]))
        for groups, rows, shape in self._blocks:
            result[groups] = left[rows].reshape(shape).mT @ right[rows].reshape(shape)
        return result

    def transform(
        self, points: np.ndarray, rotations: np.ndarray, translations: np.ndarray
    ) -> np.ndarray:
        """Apply the transform of its group to each point."""
        result = np.empty_like(points)
        for groups, rows, shape in self._blocks:
            np.matmul(
                points[rows].reshape(shape),
                rotations[groups].mT,
                out=result[rows].reshape(shape),
            )
        return result + translations[self.owners]


def _turn(rotations: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    return (rotations @ vectors[:, :, None])[:, :, 0]


def fit_rigid(
    source: np.ndarray, target: np.ndarray, groups: PointGroups
) -> tuple[np.ndarray, np.ndarray]:
    """Return the least-squares rotation and translation between the pairs of each group."""
    source_centers, target_centers = groups.mean(source), groups.mean(target)
    u, _, vt = np.linalg.svd(
        groups.products(
            source - source_centers[groups.owners], target - target_centers[groups.owners]
        )
    )
    signs = np.tile(np.eye(source.shape[1]), (len(u), 1, 1))
    signs[:, -1, -1] = np.sign(np.linalg.det(vt.mT @ u.mT))  # exclude reflections
    rotations = vt.mT @ signs @ u.mT
    return rotations, target_centers - _turn(rotations, source_centers)


def shrink(vectors: np.ndarray, p: float, penalty: float) -> np.ndarray:
    """Return, for each row ``h``, the ``z`` minimizing ``|z|^p + penalty/2 |z - h|^2``.

    The minimizer is ``beta h``. Setting the derivative to zero gives the fixed
    point ``beta = 1 - p/penalty |h|^(p-2) beta^(p-1)``. Below a threshold on
    ``|h|``, zero has a lower cost than this stationary point.
    """
    norms = np.linalg.norm(vectors, axis=1)
    smallest = (2 * (1 - p) / penalty) ** (1 / (2 - p))  # least nonzero |z|
    # For p = 1 the power below is 0^0, which NumPy evaluates to 1 as required.
    threshold = smallest + p / penalty * np.power(smallest, p - 1)
    scale = np.zeros(len(vectors))
    active = norms > threshold
    size = norms[active]
    beta = np.ones(len(size))
    # Starting from 1, the iterates decrease monotonically to the larger root.
    for _ in range(1 if p == 1 else 50):
        beta = 1 - p / penalty * size ** (p - 2) * beta ** (p - 1)
    scale[active] = beta
    return vectors * scale[:, None]


def fit_rigid_sparse(
    source: np.ndarray, target: np.ndarray, groups: PointGroups, config: IcpConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Return, for each group, the transform minimizing the sum of ``||R x + t - y||^p``."""
    multipliers = np.zeros_like(source)
    moved = source
    for _ in range(config.admm_iterations):
        slack = shrink(moved - target + multipliers, config.p, config.penalty)
        rotations, translations = fit_rigid(source, target + slack - multipliers, groups)
        moved = groups.transform(source, rotations, translations)
        multipliers = multipliers + moved - target - slack
    return rotations, translations


def sparse_icp(
    sources: list[np.ndarray], targets: list[np.ndarray], config: IcpConfig
) -> list[RigidTransform]:
    """Align each of the ``sources`` to the target at the same position in ``targets``.

    The search starts from the translation between the two centroids or from the
    identity. The paper does not specify this. The identity tends to get stuck
    when objects move further per frame than the distance between clusters.

    Following the sum over target clusters in Eqs. (6) and (7), every target
    point is paired with its closest transformed source point. Iteration stops
    when no source point moves by more than ``tolerance``.
    """
    if len(sources) == 0:
        return []
    # Objects of equal size next to each other are fitted together.
    active = np.argsort([len(target) for target in targets], kind="stable")
    source_groups = PointGroups([len(sources[k]) for k in active])
    target_groups = PointGroups([len(targets[k]) for k in active])
    moved = np.concatenate([sources[k] for k in active])
    target = np.concatenate([targets[k] for k in active])
    dim = moved.shape[1]
    rotations, translations = (
        np.tile(np.eye(dim), (len(active), 1, 1)),
        np.zeros((len(active), dim)),
    )
    if config.initialization == "centroid":
        translations[active] = target_groups.mean(target) - source_groups.mean(moved)
        moved = moved + translations[active][source_groups.owners]
    for _ in range(config.max_iterations):
        pairs = np.empty(len(target), dtype=int)
        for start, size, first, count in zip(
            source_groups.starts,
            source_groups.sizes,
            target_groups.starts,
            target_groups.sizes,
            strict=True,
        ):
            _, index = cKDTree(moved[start : start + size]).query(target[first : first + count])
            pairs[first : first + count] = start + index
        turns, shifts = fit_rigid_sparse(moved[pairs], target, target_groups, config)
        updated = source_groups.transform(moved, turns, shifts)
        rotations[active] = turns @ rotations[active]
        translations[active] = _turn(turns, translations[active]) + shifts
        changes = np.linalg.norm(updated - moved, axis=1)
        going = np.maximum.reduceat(changes, source_groups.starts) >= config.tolerance
        if not going.any():
            break
        active = active[going]
        moved, target = updated[going[source_groups.owners]], target[going[target_groups.owners]]
        source_groups = PointGroups(source_groups.sizes[going])
        target_groups = PointGroups(target_groups.sizes[going])
    return [RigidTransform(*pair) for pair in zip(rotations, translations, strict=True)]

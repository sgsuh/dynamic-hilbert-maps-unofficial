"""Rigid registration with sparse ICP (Section III-B of the paper).

The alignment step minimizes the sum of ``||R x_i + t - y_i||^p``. With ``p = 1``
this is the objective printed in Eqs. (6) and (7). It is solved with the
alternating direction method of multipliers (ADMM), derived here from that
objective.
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


def fit_rigid(source: np.ndarray, target: np.ndarray) -> RigidTransform:
    """Return the least-squares rigid transform between paired points."""
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - source_center).T @ (target - target_center))
    signs = np.ones(source.shape[1])
    signs[-1] = np.sign(np.linalg.det(vt.T @ u.T))  # exclude reflections
    rotation = vt.T @ np.diag(signs) @ u.T
    return RigidTransform(rotation, target_center - rotation @ source_center)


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


def fit_rigid_sparse(source: np.ndarray, target: np.ndarray, config: IcpConfig) -> RigidTransform:
    """Return the rigid transform minimizing the sum of ``||R x + t - y||^p``."""
    multipliers = np.zeros_like(source)
    transform = RigidTransform.identity(source.shape[1])
    for _ in range(config.admm_iterations):
        residuals = transform.apply(source) - target
        slack = shrink(residuals + multipliers, config.p, config.penalty)
        transform = fit_rigid(source, target + slack - multipliers)
        multipliers = multipliers + transform.apply(source) - target - slack
    return transform


def sparse_icp(source: np.ndarray, target: np.ndarray, config: IcpConfig) -> RigidTransform:
    """Align ``source`` to ``target``.

    The search starts from the translation between the two centroids or from the
    identity. The paper does not specify this. The identity tends to get stuck
    when objects move further per frame than the distance between clusters.

    Following the sum over target clusters in Eqs. (6) and (7), every target
    point is paired with its closest transformed source point. Iteration stops
    when no source point moves by more than ``tolerance``.
    """
    if len(source) == 0 or len(target) == 0:
        raise ValueError("both point sets must be non-empty")
    total = RigidTransform.identity(source.shape[1])
    if config.initialization == "centroid":
        total = RigidTransform(total.rotation, target.mean(axis=0) - source.mean(axis=0))
    moved = total.apply(source)
    for _ in range(config.max_iterations):
        _, index = cKDTree(moved).query(target)
        step = fit_rigid_sparse(moved[index], target, config)
        updated = step.apply(moved)
        total = RigidTransform(
            step.rotation @ total.rotation, step.rotation @ total.translation + step.translation
        )
        change = np.linalg.norm(updated - moved, axis=1).max()
        moved = updated
        if change < config.tolerance:
            break
    return total

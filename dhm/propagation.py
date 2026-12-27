"""Propagation of object motion and uncertainty to clusters (Section III-D)."""

from __future__ import annotations

import numpy as np

from dhm.clustering import Clusters
from dhm.motion_model import MotionModel, PlanarMotion


def location_covariance(model: MotionModel, dim: int) -> np.ndarray:
    """Return the positional block of P, with zeros for the vertical axis in 3D."""
    covariance = np.zeros((dim, dim))
    covariance[:2, :2] = model.covariance[:2, :2]
    return covariance


def effective_covariances(covariances: np.ndarray, model: MotionModel) -> np.ndarray:
    """Return ``Sigma' = Sigma + P``, used for training and inference."""
    return covariances + location_covariance(model, covariances.shape[-1])


def decay_factors(covariances: np.ndarray, model: MotionModel) -> np.ndarray:
    """Return ``rho``, the ratio of the eigenvalue products of Sigma and Sigma + P."""
    inflated = effective_covariances(covariances, model)
    return np.linalg.det(covariances) / np.linalg.det(inflated)


def propagate_clusters(
    clusters: Clusters,
    weights: np.ndarray,
    motion: PlanarMotion,
    model: MotionModel,
    rotate_centers: bool = False,
    previous_model: MotionModel | None = None,
) -> tuple[Clusters, np.ndarray]:
    """Move the clusters of one object by one time step, Eqs. (13) to (15).

    ``model`` is the motion model after the step. The returned covariances do not
    include P; use :func:`effective_covariances` to evaluate kernels.

    Eq. (13) only translates the centers, which is exact for a rotating object
    only at its centroid. ``rotate_centers`` also turns them about the centroid;
    this is not in the paper.

    The paper multiplies the weights by ``rho``, which depends on the whole of P,
    at every step. If ``previous_model`` is given, the weights are multiplied by
    the ratio of the new ``rho`` to the previous one instead, so that each
    increase of P counts once. This is not in the paper either.
    """
    dim = clusters.means.shape[1]
    c, s = np.cos(motion.yaw), np.sin(motion.yaw)
    rotation = np.eye(dim)
    rotation[:2, :2] = [[c, -s], [s, c]]
    shift = np.zeros(dim)
    shift[:2] = motion.displacement

    means = clusters.means + shift
    if rotate_centers:
        center = clusters.means.mean(axis=0)
        means = (clusters.means - center) @ rotation.T + center + shift
    covariances = rotation @ clusters.covariances @ rotation.T
    decay = decay_factors(covariances, model)
    if previous_model is not None:
        decay = decay / decay_factors(clusters.covariances, previous_model)
    return Clusters(means, covariances), weights * decay

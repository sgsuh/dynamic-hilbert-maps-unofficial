"""Ground removal for 3D scans.

The paper does not mention ground points. Left in place, they would link nearby
objects during segmentation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GroundConfig:
    """Parameters of the ground plane fit; see ``configs/kitti.yaml``."""

    inlier_distance: float
    clearance: float
    max_tilt_deg: float
    hypotheses: int
    sample_size: int

    def __post_init__(self) -> None:
        if min(self.inlier_distance, self.max_tilt_deg, self.hypotheses) <= 0:
            raise ValueError("ground parameters must be positive")
        if self.sample_size < 3 or self.clearance < 0:
            raise ValueError("sample_size must be at least 3 and clearance non-negative")


@dataclass(frozen=True)
class Plane:
    """Plane with an upward unit normal; ``normal @ x + offset`` is the height of x."""

    normal: np.ndarray
    offset: float

    def height(self, points: np.ndarray) -> np.ndarray:
        return points @ self.normal + self.offset


def fit_ground_plane(points: np.ndarray, config: GroundConfig, rng: np.random.Generator) -> Plane:
    """Fit the nearly horizontal plane with the most inliers (RANSAC).

    The z axis of ``points`` must point roughly upwards. The best hypothesis is
    refined by least squares on its inliers.
    """
    if len(points) > config.sample_size:
        points = points[rng.choice(len(points), config.sample_size, replace=False)]
    if len(points) < 3:
        raise ValueError("at least three points are needed to fit the ground")
    corners = points[rng.integers(len(points), size=(config.hypotheses, 3))]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = np.abs(normals[:, 2]) > np.cos(np.deg2rad(config.max_tilt_deg)) * lengths
    if not valid.any():
        raise ValueError("no nearly horizontal plane was found")
    normals = normals[valid] / (lengths[valid] * np.sign(normals[valid, 2]))[:, None]
    offsets = -np.einsum("ij,ij->i", normals, corners[valid, 0])

    close = np.abs(points @ normals.T + offsets) < config.inlier_distance
    inliers = points[close[:, close.sum(axis=0).argmax()]]
    center = inliers.mean(axis=0)
    normal = np.linalg.svd(inliers - center, full_matrices=False)[2][-1]
    normal = normal * np.sign(normal[2])
    return Plane(normal, float(-normal @ center))


def ground_mask(points: np.ndarray, config: GroundConfig, rng: np.random.Generator) -> np.ndarray:
    """Return a mask of points less than ``clearance`` above the fitted plane."""
    return fit_ground_plane(points, config, rng).height(points) < config.clearance

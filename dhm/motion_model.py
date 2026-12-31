"""Kalman filter motion model of a single object (Section III-C of the paper).

The state is ``[x, y, theta, vx, vy, vtheta]`` and moves with constant velocity.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from dhm.clustering import Clusters


@dataclass(frozen=True)
class MotionModelConfig:
    """Parameters of the motion model; see ``configs/motion.yaml``."""

    observation: str
    process_noise: float | None
    observation_noise: float | None
    initial_velocity: str

    def __post_init__(self) -> None:
        if self.observation not in ("velocity", "position"):
            raise ValueError("observation must be 'velocity' or 'position'")
        if any(n is not None and n <= 0 for n in (self.process_noise, self.observation_noise)):
            raise ValueError("noise values must be positive")
        if self.initial_velocity not in ("rest", "measured"):
            raise ValueError("initial_velocity must be 'rest' or 'measured'")


@dataclass(frozen=True)
class PlanarMotion:
    """Displacement of an object and its rotation over one time step."""

    displacement: np.ndarray  # shape (2,), meters
    yaw: float  # radians


def wrap_angle(angle: float) -> float:
    """Return the equivalent angle in [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def transition_matrix(dt: float) -> np.ndarray:
    """Return F from Eq. (12)."""
    return np.eye(6) + dt * np.eye(6, k=3)


def observation_matrix(observation: str) -> np.ndarray:
    """Return H; ``velocity`` is Eq. (12) and ``position`` is not from the paper."""
    zero, identity = np.zeros((3, 3)), np.eye(3)
    return np.hstack([zero, identity] if observation == "velocity" else [identity, zero])


@dataclass(frozen=True)
class MotionModel:
    """State estimate and its covariance.

    ``measured`` tells whether the motion of the object was ever measured.
    """

    state: np.ndarray
    covariance: np.ndarray
    measured: bool = False

    @classmethod
    def from_clusters(cls, clusters: Clusters) -> MotionModel:
        """Start at rest at the object centroid, with zero covariance.

        The orientation is the principal axis of the object in the horizontal
        plane. An axis has no sign, so it lies in (-pi/2, pi/2].
        """
        means = clusters.means[:, :2]
        center = means.mean(axis=0)
        spread = (means - center).T @ (means - center) / len(means)
        spread = spread + clusters.covariances[:, :2, :2].mean(axis=0)
        x, y = np.linalg.eigh(spread)[1][:, -1]
        theta = np.arctan2(y, x)
        if theta <= -np.pi / 2:
            theta += np.pi
        elif theta > np.pi / 2:
            theta -= np.pi
        return cls(np.array([*center, theta, 0.0, 0.0, 0.0]), np.zeros((6, 6)))

    def predict(self, dt: float, process_noise: float) -> MotionModel:
        """Apply Eqs. (8) and (9)."""
        transition = transition_matrix(dt)
        covariance = transition @ self.covariance @ transition.T + process_noise * np.eye(6)
        return replace(self, state=transition @ self.state, covariance=covariance)

    def update(
        self, measurement: np.ndarray, observation: str, observation_noise: float
    ) -> MotionModel:
        """Apply Eqs. (10) and (11)."""
        h = observation_matrix(observation)
        innovation = measurement - h @ self.state
        if observation == "position":
            innovation[2] = wrap_angle(innovation[2])
        residual_covariance = h @ self.covariance @ h.T + observation_noise * np.eye(3)
        gain = np.linalg.solve(residual_covariance, h @ self.covariance).T
        covariance = (np.eye(6) - gain @ h) @ self.covariance
        return MotionModel(
            self.state + gain @ innovation, (covariance + covariance.T) / 2, measured=True
        )

    def step(
        self,
        measured: PlanarMotion | None,
        dt: float,
        cluster_resolution: float,
        config: MotionModelConfig,
    ) -> tuple[MotionModel, PlanarMotion]:
        """Advance by one time step and return the motion to apply to the clusters.

        ``measured`` is the ICP motion of a reobserved object, or ``None`` if only
        the prediction can be made. As in Eqs. (13) and (14), reobserved clusters
        follow the ICP motion itself; the others follow the predicted one. Noise
        values default to the cluster resolution, as in the paper.

        If ``initial_velocity`` is ``measured``, the first measurement also replaces the
        velocity before the step. The covariance is the same as for ``rest``. This is not
        in the paper.
        """
        q = cluster_resolution if config.process_noise is None else config.process_noise
        r = cluster_resolution if config.observation_noise is None else config.observation_noise
        start = self
        if measured is not None and not self.measured and config.initial_velocity == "measured":
            velocity = np.array([*measured.displacement, measured.yaw]) / dt
            start = replace(self, state=np.concatenate([self.state[:3], velocity]))
        predicted = start.predict(dt, q)
        if measured is None:
            change = predicted.state - self.state
            return predicted, PlanarMotion(change[:2], float(change[2]))
        motion = np.array([*measured.displacement, measured.yaw])
        # ICP only measures motion, so a position is the last one plus the motion.
        value = motion / dt if config.observation == "velocity" else self.state[:3] + motion
        return predicted.update(value, config.observation, r), measured

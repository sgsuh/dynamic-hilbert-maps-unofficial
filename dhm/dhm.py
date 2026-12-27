"""Dynamic Hilbert map: accumulated map and future predictions (Section III-D)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree
from scipy.special import expit

from dhm.association import NO_MATCH, NO_OBJECT
from dhm.clustering import Clusters
from dhm.hilbert_map import StaticMapConfig, extract_hinges, gaussian_features, train_sgd
from dhm.motion import MotionConfig, estimate_motion
from dhm.motion_model import MotionModel, PlanarMotion
from dhm.propagation import effective_covariances, propagate_clusters

STATIC = -1


@dataclass(frozen=True)
class DhmConfig:
    """Parameters of the accumulated map; see ``configs/dhm.yaml``."""

    warm_start: bool
    weight_decay: str
    density_check: str
    free_half_life: float | None
    free_yields: bool

    def __post_init__(self) -> None:
        if self.free_half_life is not None and self.free_half_life <= 0:
            raise ValueError("free_half_life must be positive")
        if self.weight_decay not in ("paper", "incremental"):
            raise ValueError("weight_decay must be 'paper' or 'incremental'")
        if self.density_check not in ("all", "same_class"):
            raise ValueError("density_check must be 'all' or 'same_class'")

    @classmethod
    def from_yaml(cls, path: str | Path) -> DhmConfig:
        with open(path, encoding="utf-8") as file:
            return cls(**yaml.safe_load(file))


@dataclass(frozen=True)
class AccumulatedMap:
    """Hinges and motion models of ``H_a`` at one time step.

    ``tracks`` holds the motion model of each hinge, or ``STATIC`` for hinges
    from free space, which have none. Covariances do not include P.
    """

    clusters: Clusters
    weights: np.ndarray
    tracks: np.ndarray
    models: dict[int, MotionModel]

    def advance(
        self,
        measured: dict[int, PlanarMotion],
        dt: float,
        resolution: float,
        motion: MotionConfig,
        weight_decay: str,
    ) -> AccumulatedMap:
        """Move every object by one step; those not in ``measured`` are predicted."""
        means, covariances = self.clusters.means.copy(), self.clusters.covariances.copy()
        weights, models = self.weights.copy(), {}
        for track, model in self.models.items():
            models[track], applied = model.step(
                measured.get(track), dt, resolution, motion.motion_model
            )
            own = self.tracks == track
            if not own.any():
                continue
            moved, weights[own] = propagate_clusters(
                Clusters(means[own], covariances[own]),
                weights[own],
                applied,
                models[track],
                motion.rotate_centers,
                model if weight_decay == "incremental" else None,
            )
            means[own], covariances[own] = moved.means, moved.covariances
        return AccumulatedMap(Clusters(means, covariances), weights, self.tracks, models)

    def effective_covariances(self) -> np.ndarray:
        """Return ``Sigma' = Sigma + P`` for every hinge."""
        covariances = self.clusters.covariances.copy()
        for track, model in self.models.items():
            own = self.tracks == track
            covariances[own] = effective_covariances(covariances[own], model)
        return covariances

    def features(self, points: np.ndarray, cutoff: float):
        """Return kernel values using ``Sigma' = Sigma + P``."""
        means = self.clusters.means
        return gaussian_features(points, means, self.effective_covariances(), cutoff)

    def object_coverage(self, points: np.ndarray, cutoff: float) -> np.ndarray:
        """Return the largest kernel value of any object hinge at each point."""
        own = self.tracks != STATIC
        if not own.any() or len(points) == 0:
            return np.zeros(len(points))
        covariances = self.effective_covariances()[own]
        kernels = gaussian_features(points, self.clusters.means[own], covariances, cutoff)
        return kernels.max(axis=1).toarray().ravel()


@dataclass(frozen=True)
class _Observation:
    """Occupied clusters of the last frame (``H_p``), their segments and tracks."""

    means: np.ndarray
    segments: np.ndarray
    segment_tracks: np.ndarray


class DynamicHilbertMap:
    """Occupancy map that tracks objects and predicts future occupancy.

    ``H_p`` and ``H_c`` are only used through their clusters, so no classifier is
    trained for them.
    """

    def __init__(self, static: StaticMapConfig, motion: MotionConfig, config: DhmConfig) -> None:
        self.static = static
        self.motion = motion
        self.config = config
        self.accumulated: AccumulatedMap | None = None
        self._previous: _Observation | None = None
        self._next_track = 0

    def update(
        self, points: np.ndarray, labels: np.ndarray, dt: float, rng: np.random.Generator
    ) -> None:
        """Incorporate a frame observed ``dt`` after the previous one."""
        clusters, occupied = extract_hinges(points, labels, self.static, rng)
        means = clusters.means[occupied]
        segments = self.motion.segment(means, self.static.cluster_resolution)
        n_segments = segments.max(initial=NO_OBJECT) + 1
        segment_tracks = np.full(n_segments, NO_MATCH)

        if self.accumulated is None:
            dim = points.shape[1]
            empty = Clusters(np.empty((0, dim)), np.empty((0, dim, dim)))
            current = AccumulatedMap(empty, np.empty(0), np.empty(0, dtype=int), {})
        else:
            measured, segment_tracks = self._match(means, segments, n_segments)
            current = self.accumulated.advance(
                measured,
                dt,
                self.static.cluster_resolution,
                self.motion,
                self.config.weight_decay,
            )

        models = dict(current.models)
        for segment in np.flatnonzero(segment_tracks == NO_MATCH):
            own = np.flatnonzero(occupied)[segments == segment]
            models[self._next_track] = MotionModel.from_clusters(
                Clusters(clusters.means[own], clusters.covariances[own])
            )
            segment_tracks[segment] = self._next_track
            self._next_track += 1

        tracks = np.full(len(clusters), STATIC)
        is_noise = np.zeros(len(clusters), dtype=bool)
        is_noise[occupied] = segments == NO_OBJECT
        in_object = np.flatnonzero(occupied & ~is_noise)
        tracks[in_object] = segment_tracks[segments[segments != NO_OBJECT]]

        current = replace(current, models=models)
        current = self._add_hinges(current, clusters, tracks, ~is_noise)
        initial = current.weights if self.config.warm_start else np.zeros(len(current.weights))
        features = current.features(points, self.static.kernel_cutoff)
        weights = train_sgd(features, labels, initial, self.static, rng)
        self.accumulated = replace(current, weights=weights)
        self._previous = _Observation(means, segments, segment_tracks)

    def _match(self, means: np.ndarray, segments: np.ndarray, n_segments: int):
        """Return the measured motion per track, and the track of each new segment."""
        previous = self._previous
        association, transforms = estimate_motion(
            previous.means, previous.segments, means, segments, self.motion
        )
        measured = {}
        segment_tracks = np.full(n_segments, NO_MATCH)
        # If several objects match one segment, the closest passes on its track.
        for source in np.argsort(association.distance, kind="stable"):
            target = association.target[source]
            if target == NO_MATCH:
                continue
            track = int(previous.segment_tracks[source])
            center = previous.means[previous.segments == source].mean(axis=0)
            transform = transforms[source]
            measured[track] = PlanarMotion(transform.displacement(center)[:2], transform.yaw)
            if segment_tracks[target] == NO_MATCH:
                segment_tracks[target] = track
        return measured, segment_tracks

    def _add_hinges(
        self, current: AccumulatedMap, new: Clusters, tracks: np.ndarray, candidates: np.ndarray
    ) -> AccumulatedMap:
        """Add new clusters further than ``r_c / 2`` from the existing hinges."""
        distances = np.full(len(new), np.inf)
        groups = [(np.ones(len(current.tracks), dtype=bool), np.ones(len(new), dtype=bool))]
        if self.config.density_check == "same_class":
            groups = [
                (current.tracks == STATIC, tracks == STATIC),
                (current.tracks != STATIC, tracks != STATIC),
            ]
        for existing, own in groups:
            if existing.any() and own.any():
                tree = cKDTree(current.clusters.means[existing])
                distances[own] = tree.query(new.means[own])[0]
        added = candidates & (distances > self.static.cluster_resolution / 2)
        clusters = Clusters(
            np.concatenate([current.clusters.means, new.means[added]]),
            np.concatenate([current.clusters.covariances, new.covariances[added]]),
        )
        return replace(
            current,
            clusters=clusters,
            weights=np.concatenate([current.weights, np.zeros(added.sum())]),
            tracks=np.concatenate([current.tracks, tracks[added]]),
        )

    def forecast(self, steps: int, dt: float) -> AccumulatedMap:
        """Return the accumulated map ``steps`` time steps after the last update.

        The options ``free_half_life`` and ``free_yields`` weaken hinges from free
        space here, and only here: the accumulated map itself is not affected.
        """
        if self.accumulated is None:
            raise RuntimeError("the map has not been updated yet")
        if steps < 0:
            raise ValueError("steps must be non-negative")
        future = self.accumulated
        for _ in range(steps):
            future = future.advance(
                {}, dt, self.static.cluster_resolution, self.motion, self.config.weight_decay
            )
        return replace(future, weights=self._weaken_free_space(future, steps))

    def _weaken_free_space(self, future: AccumulatedMap, steps: int) -> np.ndarray:
        """Return the weights of ``future`` after the free-space options."""
        weights = future.weights.copy()
        free = future.tracks == STATIC
        if self.config.free_half_life is not None:
            weights[free] *= 0.5 ** (steps / self.config.free_half_life)
        if self.config.free_yields and steps > 0:
            # Only objects that arrive count. Free space next to an object that
            # stays was observed together with it, so it remains valid.
            centers, cutoff = future.clusters.means[free], self.static.kernel_cutoff
            now = self.accumulated.object_coverage(centers, cutoff)
            arrival = future.object_coverage(centers, cutoff) - now
            weights[free] *= 1 - np.maximum(arrival, 0)
        return weights

    def predict(self, points: np.ndarray, steps: int = 0, dt: float = 1.0) -> np.ndarray:
        """Return occupancy probabilities ``steps`` time steps after the last update."""
        future = self.forecast(steps, dt)
        return expit(future.features(points, self.static.kernel_cutoff) @ future.weights)

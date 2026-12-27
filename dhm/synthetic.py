"""Synthetic 2D LiDAR scenes with known occupancy and object motion."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

NO_HIT = -1


@dataclass(frozen=True)
class Box:
    """Filled rectangle moving with constant linear and angular velocity.

    ``size`` is (length, width), with the length along the heading. The linear
    velocity is expressed in the world frame and the yaw rate rotates the box
    about its center.
    """

    name: str
    center: tuple[float, float]
    size: tuple[float, float]
    heading: float = 0.0
    velocity: tuple[float, float] = (0.0, 0.0)
    yaw_rate: float = 0.0

    def __post_init__(self) -> None:
        if min(self.size) <= 0:
            raise ValueError(f"{self.name}: box size must be positive")

    @property
    def is_dynamic(self) -> bool:
        return any(self.velocity) or self.yaw_rate != 0

    def state(self, time: float) -> np.ndarray:
        """Return ``[x, y, theta, vx, vy, vtheta]``; theta is not wrapped."""
        x, y = self.center
        vx, vy = self.velocity
        return np.array(
            [
                x + vx * time,
                y + vy * time,
                self.heading + self.yaw_rate * time,
                vx,
                vy,
                self.yaw_rate,
            ]
        )

    def _rotation(self, time: float) -> np.ndarray:
        """Return the matrix whose columns are the box axes in the world frame."""
        theta = self.heading + self.yaw_rate * time
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, -s], [s, c]])

    def to_local(self, points: np.ndarray, time: float) -> np.ndarray:
        """Express world points of shape (N, 2) in the box frame."""
        return (points - self.state(time)[:2]) @ self._rotation(time)

    def corners(self, time: float) -> np.ndarray:
        """Return the four corners in counter-clockwise order, shape (4, 2)."""
        signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        local = signs * np.array(self.size) / 2
        return local @ self._rotation(time).T + self.state(time)[:2]

    def contains(self, points: np.ndarray, time: float) -> np.ndarray:
        """Return a mask of points inside the box or on its boundary."""
        half = np.array(self.size) / 2
        return np.all(np.abs(self.to_local(points, time)) <= half, axis=1)

    def intersect(self, origin: np.ndarray, directions: np.ndarray, time: float) -> np.ndarray:
        """Return the distance along each unit ray to the box, ``inf`` if missed."""
        local_origin = self.to_local(origin[None], time)[0]
        local_directions = directions @ self._rotation(time)
        half = np.array(self.size) / 2

        # Slab method. A ray parallel to a slab never crosses its two planes, so
        # it is either between them everywhere or misses the box.
        parallel = np.abs(local_directions) < 1e-12
        safe = np.where(parallel, 1.0, local_directions)
        first, second = (-half - local_origin) / safe, (half - local_origin) / safe
        between = np.abs(local_origin) <= half
        near = np.where(parallel, np.where(between, -np.inf, np.inf), np.minimum(first, second))
        far = np.where(parallel, np.where(between, np.inf, -np.inf), np.maximum(first, second))
        enter, leave = near.max(axis=1), far.min(axis=1)
        return np.where((enter <= leave) & (enter >= 0), enter, np.inf)


@dataclass(frozen=True)
class Lidar:
    """Planar LiDAR with evenly spaced beams and Gaussian range noise."""

    position: tuple[float, float]
    heading: float
    fov: float
    n_beams: int
    max_range: float
    range_noise_std: float = 0.0

    def __post_init__(self) -> None:
        if self.n_beams < 1 or self.max_range <= 0 or self.range_noise_std < 0:
            raise ValueError("invalid LiDAR parameters")

    def directions(self) -> np.ndarray:
        angles = self.heading + np.linspace(-self.fov / 2, self.fov / 2, self.n_beams)
        return np.stack([np.cos(angles), np.sin(angles)], axis=1)


@dataclass(frozen=True)
class FreeSpaceSampling:
    """How free points are placed along each ray (not specified by the paper)."""

    spacing: float
    margin: float

    def __post_init__(self) -> None:
        if self.spacing <= 0 or self.margin < 0:
            raise ValueError("spacing must be positive and margin non-negative")


@dataclass(frozen=True)
class Frame:
    """One simulated scan.

    ``ranges`` holds measured distances, or the maximum range for beams without
    a return. ``object_ids`` holds the index of the box hit by each beam, or
    ``NO_HIT``; it is ground truth and must not be given to the mapping method.
    ``free_beams`` holds the beam index of each free point.
    """

    time: float
    origin: np.ndarray
    directions: np.ndarray
    ranges: np.ndarray
    object_ids: np.ndarray
    free: np.ndarray
    free_beams: np.ndarray

    @property
    def hit(self) -> np.ndarray:
        return self.object_ids != NO_HIT

    @property
    def occupied(self) -> np.ndarray:
        """Measured return positions, in beam order, shape (N, 2)."""
        return self.origin + self.directions[self.hit] * self.ranges[self.hit, None]

    def labelled_points(self, beams: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return points and labels, +1 for occupied and -1 for free.

        ``beams`` is an optional mask that restricts the result to some beams.
        """
        if beams is None:
            beams = np.ones(len(self.ranges), dtype=bool)
        occupied, free = self.occupied[beams[self.hit]], self.free[beams[self.free_beams]]
        labels = np.concatenate([np.ones(len(occupied)), -np.ones(len(free))])
        return np.concatenate([occupied, free]), labels


def sample_free_points(
    origin: np.ndarray,
    directions: np.ndarray,
    ranges: np.ndarray,
    hit: np.ndarray,
    sampling: FreeSpaceSampling,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample points along rays every ``spacing``, with a random offset per ray.

    Returns the points and the index of the beam each one belongs to.
    """
    limits = np.where(hit, ranges - sampling.margin, ranges)
    offsets = rng.uniform(0, sampling.spacing, len(ranges))
    counts = np.maximum(np.ceil((limits - offsets) / sampling.spacing), 0).astype(int)
    beams = np.repeat(np.arange(len(ranges)), counts)
    steps = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    distances = offsets[beams] + steps * sampling.spacing
    return origin + directions[beams] * distances[:, None], beams


@dataclass(frozen=True)
class SyntheticScene:
    """Boxes observed by a static LiDAR at a fixed frame interval."""

    objects: tuple[Box, ...]
    lidar: Lidar
    free_space: FreeSpaceSampling
    dt: float
    n_frames: int
    seed: int = 0

    def __post_init__(self) -> None:
        if self.dt <= 0 or self.n_frames < 1:
            raise ValueError("dt and n_frames must be positive")

    @classmethod
    def from_yaml(cls, path: str | Path) -> SyntheticScene:
        with open(path, encoding="utf-8") as file:
            config = yaml.safe_load(file)
        lidar = dict(config.pop("lidar"))
        lidar["position"] = tuple(lidar["position"])
        lidar["heading"] = np.deg2rad(lidar.pop("heading_deg"))
        lidar["fov"] = np.deg2rad(lidar.pop("fov_deg"))
        objects = []
        for entry in config.pop("objects"):
            entry = {k: tuple(v) if isinstance(v, list) else v for k, v in entry.items()}
            entry["heading"] = np.deg2rad(entry.pop("heading_deg", 0.0))
            entry["yaw_rate"] = np.deg2rad(entry.pop("yaw_rate_deg", 0.0))
            objects.append(Box(**entry))
        return cls(
            objects=tuple(objects),
            lidar=Lidar(**lidar),
            free_space=FreeSpaceSampling(**config.pop("free_space")),
            **config,
        )

    def is_occupied(self, points: np.ndarray, time: float) -> np.ndarray:
        """Return the true occupancy of world points, including box interiors."""
        return np.any([box.contains(points, time) for box in self.objects], axis=0)

    def states(self, time: float) -> np.ndarray:
        """Return the true states of all objects, shape (n_objects, 6)."""
        return np.array([box.state(time) for box in self.objects])

    def frame(self, index: int) -> Frame:
        """Simulate one scan; the result depends only on the seed and the index."""
        if not 0 <= index < self.n_frames:
            raise IndexError(f"frame {index} is outside [0, {self.n_frames})")
        rng = np.random.default_rng([self.seed, index])
        time = index * self.dt
        origin = np.array(self.lidar.position, dtype=float)
        if self.is_occupied(origin[None], time)[0]:
            raise ValueError(f"the LiDAR is inside an object at t = {time:g} s")

        directions = self.lidar.directions()
        distances = np.array([box.intersect(origin, directions, time) for box in self.objects])
        nearest = distances.argmin(axis=0)
        true_ranges = distances.min(axis=0)
        hit = true_ranges <= self.lidar.max_range
        noise = rng.normal(0, self.lidar.range_noise_std, len(directions))
        ranges = np.where(hit, np.maximum(true_ranges + noise, 0), self.lidar.max_range)
        free, free_beams = sample_free_points(origin, directions, ranges, hit, self.free_space, rng)
        return Frame(
            time=time,
            origin=origin,
            directions=directions,
            ranges=ranges,
            object_ids=np.where(hit, nearest, NO_HIT),
            free=free,
            free_beams=free_beams,
        )

    def __iter__(self) -> Iterator[Frame]:
        return (self.frame(index) for index in range(self.n_frames))

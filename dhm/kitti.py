"""Loader for KITTI raw sequences ("synced+rectified" data).

Scans are transformed to the LiDAR frame of the first scan using GPS/IMU data, so
that static structure stays in place while the recording vehicle moves. Points
within one scan are not corrected for motion during the sweep.
"""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from dhm.free_space import FreeSpaceSampling, sample_free_points
from dhm.ground import GroundConfig, ground_mask

EARTH_RADIUS = 6378137.0  # meters


@dataclass(frozen=True)
class KittiConfig:
    """Preprocessing parameters; see ``configs/kitti.yaml``."""

    seed: int
    min_range: float
    max_range: float
    ground: GroundConfig
    free_rays: int
    free_space: FreeSpaceSampling

    def __post_init__(self) -> None:
        if not 0 <= self.min_range < self.max_range:
            raise ValueError("ranges must satisfy 0 <= min_range < max_range")
        if self.free_rays < 0:
            raise ValueError("free_rays must be non-negative")

    @classmethod
    def from_yaml(cls, path: str | Path) -> KittiConfig:
        with open(path, encoding="utf-8") as file:
            config = yaml.safe_load(file)
        ground = GroundConfig(**config.pop("ground"))
        free_space = FreeSpaceSampling(**config.pop("free_space"))
        return cls(ground=ground, free_space=free_space, **config)


@dataclass(frozen=True)
class KittiFrame:
    """One preprocessed scan in the world frame.

    ``ground`` holds returns classified as ground. They are neither occupied nor
    free, but their rays are used to sample free space.
    """

    index: int
    time: float  # seconds since the first scan
    pose: np.ndarray  # LiDAR to world, shape (4, 4)
    occupied: np.ndarray
    ground: np.ndarray
    free: np.ndarray

    def labelled_points(self) -> tuple[np.ndarray, np.ndarray]:
        """Return points and labels, +1 for occupied and -1 for free."""
        labels = np.concatenate([np.ones(len(self.occupied)), -np.ones(len(self.free))])
        return np.concatenate([self.occupied, self.free]), labels


@dataclass(frozen=True)
class Tracklet:
    """Annotated 3D box of one object over consecutive frames.

    ``positions`` are the centers of the bottom face and ``yaws`` the headings, both
    in the LiDAR frame of the respective scan.
    """

    kind: str
    size: tuple[float, float, float]  # length, width, height
    first_frame: int
    positions: np.ndarray
    yaws: np.ndarray

    def is_labelled(self, frame: int) -> bool:
        return 0 <= frame - self.first_frame < len(self.positions)

    def contains(self, points: np.ndarray, frame: int, margin: float = 0.0) -> np.ndarray:
        """Return a mask of LiDAR-frame points inside the box, grown by ``margin``."""
        if not self.is_labelled(frame):
            raise ValueError(f"{self.kind} is not labelled in frame {frame}")
        step = frame - self.first_frame
        c, s = np.cos(self.yaws[step]), np.sin(self.yaws[step])
        length, width, height = self.size
        offsets = points - self.positions[step]
        along = offsets[:, 0] * c + offsets[:, 1] * s
        across = offsets[:, 1] * c - offsets[:, 0] * s
        above = offsets[:, 2] - height / 2
        return (
            (np.abs(along) <= length / 2 + margin)
            & (np.abs(across) <= width / 2 + margin)
            & (np.abs(above) <= height / 2 + margin)
        )

    def world_positions(self, poses: np.ndarray) -> np.ndarray:
        """Return the positions in the world frame, given the poses of all frames."""
        last = self.first_frame + len(self.positions)
        return np.array(
            [
                transform_points(pose, position[None])[0]
                for pose, position in zip(
                    poses[self.first_frame : last], self.positions, strict=True
                )
            ]
        )

    def net_speed(self, sequence: KittiSequence) -> float:
        """Return the distance between the first and last position over time, in m/s.

        It is zero for objects labelled in a single frame.
        """
        if len(self.positions) < 2:
            return 0.0
        path = self.world_positions(sequence.poses)
        last = self.first_frame + len(path) - 1
        duration = sequence.times[last] - sequence.times[self.first_frame]
        return float(np.linalg.norm(path[-1] - path[0]) / duration)


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform to points of shape (N, 3)."""
    return points @ transform[:3, :3].T + transform[:3, 3]


def invert_transform(transform: np.ndarray) -> np.ndarray:
    """Return the inverse of a 4x4 rigid transform."""
    inverse = np.eye(4)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -transform[:3, :3].T @ transform[:3, 3]
    return inverse


def read_calibration(path: Path) -> np.ndarray:
    """Read the ``R`` and ``T`` entries of a calibration file as a 4x4 transform."""
    entries = {}
    for line in path.read_text().splitlines():
        key, _, values = line.partition(":")
        entries[key.strip()] = values
    transform = np.eye(4)
    transform[:3, :3] = np.array(entries["R"].split(), dtype=float).reshape(3, 3)
    transform[:3, 3] = np.array(entries["T"].split(), dtype=float)
    return transform


def imu_poses(oxts: np.ndarray) -> np.ndarray:
    """Return IMU-to-world transforms from GPS/IMU records, shape (N, 4, 4).

    The first six columns are latitude and longitude in degrees, altitude in
    meters, and roll, pitch, and yaw in radians. Positions use a Mercator
    projection scaled at the first latitude: x points east, y north, and z up.
    """
    latitude, longitude = np.deg2rad(oxts[:, 0]), np.deg2rad(oxts[:, 1])
    scale = EARTH_RADIUS * np.cos(latitude[0])
    poses = np.tile(np.eye(4), (len(oxts), 1, 1))
    poses[:, 0, 3] = scale * (longitude - longitude[0])
    northing = np.log(np.tan(np.pi / 4 + latitude / 2))
    poses[:, 1, 3] = scale * (northing - northing[0])
    poses[:, 2, 3] = oxts[:, 2] - oxts[0, 2]
    for pose, (roll, pitch, yaw) in zip(poses, oxts[:, 3:6], strict=True):
        cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        about_x = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        about_y = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        about_z = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        pose[:3, :3] = about_z @ about_y @ about_x
    return poses


def read_timestamps(path: Path) -> np.ndarray:
    """Return seconds since the first timestamp."""
    times = []
    for line in path.read_text().splitlines():
        if line.strip():
            seconds, _, fraction = line.strip().partition(".")
            moment = datetime.strptime(seconds, "%Y-%m-%d %H:%M:%S")
            times.append((moment, float(f"0.{fraction or 0}")))
    start, start_fraction = times[0]
    return np.array([(t - start).total_seconds() + f - start_fraction for t, f in times])


def read_tracklets(path: Path) -> list[Tracklet]:
    """Read ``tracklet_labels.xml``."""
    tracklets = []
    for item in ElementTree.parse(path).getroot().findall("./tracklets/item"):
        poses = item.findall("./poses/item")

        def column(name: str, poses=poses) -> np.ndarray:
            return np.array([float(pose.findtext(name)) for pose in poses])

        tracklets.append(
            Tracklet(
                kind=item.findtext("objectType"),
                size=tuple(float(item.findtext(name)) for name in ("l", "w", "h")),
                first_frame=int(item.findtext("first_frame")),
                positions=np.stack([column("tx"), column("ty"), column("tz")], axis=1),
                yaws=column("rz"),
            )
        )
    return tracklets


class KittiSequence:
    """Preprocessed scans, poses, and labels of one KITTI raw drive."""

    def __init__(self, root: str | Path, date: str, drive: str, config: KittiConfig) -> None:
        day = Path(root) / date
        self.path = day / f"{date}_drive_{drive}_sync"
        self.config = config
        self._scans = {
            int(path.stem): path
            for path in sorted((self.path / "velodyne_points" / "data").glob("*.bin"))
        }
        records = sorted((self.path / "oxts" / "data").glob("*.txt"))
        if not self._scans or not records:
            raise FileNotFoundError(f"no scans or GPS/IMU records in {self.path}")
        numbers = [int(path.stem) for path in records]
        if numbers != list(range(len(records))) or max(self._scans) >= len(records):
            raise ValueError(f"GPS/IMU records in {self.path} do not cover all scans")

        # The files count from zero, but some drives lack a few scans.
        self.frames = sorted(self._scans)
        self.times = read_timestamps(self.path / "oxts" / "timestamps.txt")
        if len(self.times) != len(records):
            raise ValueError(f"timestamps and GPS/IMU records in {self.path} differ in number")
        imu_to_velo = read_calibration(day / "calib_imu_to_velo.txt")
        oxts = np.array([np.loadtxt(path) for path in records])
        velo_to_world = imu_poses(oxts) @ invert_transform(imu_to_velo)
        self.poses = invert_transform(velo_to_world[0]) @ velo_to_world

    def __len__(self) -> int:
        return len(self.frames)

    def scan(self, index: int) -> np.ndarray:
        """Return the raw points of a frame in its LiDAR frame, shape (N, 3)."""
        values = np.fromfile(self._scans[index], dtype=np.float32)
        return values.reshape(-1, 4)[:, :3].astype(float)

    def frame(self, index: int) -> KittiFrame:
        """Preprocess one scan; the result depends only on the seed and the index."""
        rng = np.random.default_rng([self.config.seed, index])
        points, is_ground = self._classify(index, rng)
        return self._build(index, points, is_ground, self.config.free_rays, rng)

    def split(self, index: int, test_fraction: float) -> tuple[KittiFrame, KittiFrame]:
        """Preprocess one scan as two frames without common rays, for training and testing.

        The test frame samples free space along all of its rays, so that every
        test ray contributes in the same way, whether it hit an object or not.
        """
        if not 0 < test_fraction < 1:
            raise ValueError("test_fraction must be between 0 and 1")
        rng = np.random.default_rng([self.config.seed, index])
        points, is_ground = self._classify(index, rng)
        test = rng.random(len(points)) < test_fraction
        return (
            self._build(index, points[~test], is_ground[~test], self.config.free_rays, rng),
            self._build(index, points[test], is_ground[test], len(points), rng),
        )

    def _classify(self, index: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Return the points outside ``min_range`` and a mask of those on the ground."""
        points = self.scan(index)
        ranges = np.linalg.norm(points, axis=1)
        keep = ranges >= self.config.min_range
        points, near = points[keep], ranges[keep] <= self.config.max_range
        is_ground = np.zeros(len(points), dtype=bool)
        is_ground[near] = ground_mask(points[near], self.config.ground, rng)
        return points, is_ground

    def _build(
        self,
        index: int,
        points: np.ndarray,
        is_ground: np.ndarray,
        n_free_rays: int,
        rng: np.random.Generator,
    ) -> KittiFrame:
        """Sample free space and transform the points to the world frame."""
        config = self.config
        ranges = np.linalg.norm(points, axis=1)
        near = ranges <= config.max_range
        # Farther returns still show that their rays are free up to the maximum range.
        rays = rng.choice(len(points), min(n_free_rays, len(points)), replace=False)
        free, _ = sample_free_points(
            np.zeros(3),
            points[rays] / ranges[rays, None],
            np.minimum(ranges[rays], config.max_range),
            near[rays],
            config.free_space,
            rng,
        )
        pose = self.poses[index]
        return KittiFrame(
            index=index,
            time=float(self.times[index]),
            pose=pose,
            occupied=transform_points(pose, points[near & ~is_ground]),
            ground=transform_points(pose, points[is_ground]),
            free=transform_points(pose, free),
        )

    def __iter__(self) -> Iterator[KittiFrame]:
        return (self.frame(index) for index in self.frames)

    def tracklets(self) -> list[Tracklet]:
        return read_tracklets(self.path / "tracklet_labels.xml")

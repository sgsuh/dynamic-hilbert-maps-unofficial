"""Tests on a small fake sequence with the folder layout of KITTI raw archives."""

import subprocess
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from dhm.ground import GroundConfig, fit_ground_plane, ground_mask
from dhm.kitti import (
    EARTH_RADIUS,
    KittiConfig,
    KittiSequence,
    imu_poses,
    invert_transform,
    transform_points,
)

ROOT = Path(__file__).resolve().parents[1]
DATE, DRIVE = "2011_09_26", "0001"
SYNC = f"{DATE}/{DATE}_drive_{DRIVE}_sync"
LATITUDE, SPEED, YAW_STEP = 49.0, 1.0, 0.05  # degrees, m per frame, rad per frame
SENSOR_HEIGHT = 1.73


def imu_to_velo():
    """A small rotation and an offset, as between the real sensors."""
    c, s = np.cos(0.02), np.sin(0.02)
    transform = np.eye(4)
    transform[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    transform[:3, 3] = [-0.8, 0.3, -0.8]
    return transform


def oxts_record(frame):
    """The vehicle drives north and turns left."""
    record = np.zeros(30)
    record[0] = LATITUDE + np.rad2deg(SPEED * frame / EARTH_RADIUS)
    record[1], record[2] = 8.4, 110.0
    record[5] = np.pi / 2 + YAW_STEP * frame
    return record


def world_scene():
    """Ground and the visible faces of a parked car, in the first LiDAR frame."""
    rng = np.random.default_rng(0)
    ground = np.column_stack([rng.uniform(-30, 30, (4000, 2)), np.full(4000, -SENSOR_HEIGHT)])
    y, z = np.meshgrid(np.arange(-1, 1, 0.1), np.arange(-1.3, -0.3, 0.1))
    car = np.column_stack([np.full(y.size, 10.0), y.ravel(), z.ravel()])
    return ground, car


def tracklet_xml(poses):
    items = ""
    for pose in poses:
        position = transform_points(invert_transform(pose), np.array([[12.0, 0, -SENSOR_HEIGHT]]))
        yaw = -np.arctan2(pose[1, 0], pose[0, 0])
        x, y, z = position[0]
        items += (
            f"<item><tx>{x}</tx><ty>{y}</ty><tz>{z}</tz><rx>0</rx><ry>0</ry><rz>{yaw}</rz>"
            "<state>2</state></item>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes" ?><!DOCTYPE boost_serialization>'
        '<boost_serialization signature="serialization::archive" version="9">'
        '<tracklets class_id="0"><count>1</count><item_version>1</item_version><item>'
        "<objectType>Car</objectType><h>1.5</h><w>2.2</w><l>4.2</l><first_frame>1</first_frame>"
        f"<poses><count>{len(poses)}</count><item_version>2</item_version>{items}</poses>"
        "<finished>1</finished></item></tracklets></boost_serialization>"
    )


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Write fake archives and unpack them with the preparation script."""
    folder = tmp_path_factory.mktemp("kitti")
    calibration = imu_to_velo()
    velo_to_world = imu_poses(np.array([oxts_record(k) for k in range(4)]))
    velo_to_world = velo_to_world @ invert_transform(calibration)
    poses = invert_transform(velo_to_world[0]) @ velo_to_world
    ground, car = world_scene()
    with zipfile.ZipFile(folder / "sync.zip", "w") as archive:
        for k, pose in enumerate(poses):
            archive.writestr(
                f"{SYNC}/oxts/data/{k:010d}.txt", " ".join(f"{v:.12f}" for v in oxts_record(k))
            )
            if k == 2:
                continue  # some real drives lack a few scans
            points = transform_points(invert_transform(pose), np.concatenate([ground, car]))
            scan = np.column_stack([points, np.zeros(len(points))]).astype(np.float32)
            archive.writestr(f"{SYNC}/velodyne_points/data/{k:010d}.bin", scan.tobytes())
        stamps = ["2011-09-26 13:59:59.900000000"]
        stamps += [f"2011-09-26 14:00:00.{100000000 * (k - 1):09d}" for k in range(1, 4)]
        archive.writestr(f"{SYNC}/oxts/timestamps.txt", "\n".join(stamps) + "\n")
        archive.writestr(f"{SYNC}/image_00/data/0000000000.png", b"not needed")
        archive.writestr("../escape.txt", b"must not be extracted")
    with zipfile.ZipFile(folder / "calib.zip", "w") as archive:
        rotation = " ".join(map(str, calibration[:3, :3].ravel()))
        offset = " ".join(map(str, calibration[:3, 3]))
        text = f"calib_time: 25-May-2012 16:47:16\nR: {rotation}\nT: {offset}\n"
        archive.writestr(f"{DATE}/calib_imu_to_velo.txt", text)
    with zipfile.ZipFile(folder / "tracklets.zip", "w") as archive:
        archive.writestr(f"{SYNC}/tracklet_labels.xml", tracklet_xml(poses[1:]))
    return folder, prepare(folder)


def prepare(folder):
    command = [sys.executable, str(ROOT / "scripts" / "prepare_kitti.py")]
    command += ["--archives", str(folder), "--output", str(folder / "raw")]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def config():
    return KittiConfig.from_yaml(ROOT / "configs" / "kitti.yaml")


@pytest.fixture
def sequence(data, config):
    return KittiSequence(data[0] / "raw", DATE, DRIVE, config)


def test_preparation_extracts_only_needed_files_once(data):
    folder, output = data
    assert "sync.zip: 8 files extracted, 0 already present" in output
    assert not list(folder.rglob("*.png"))
    assert not list(folder.parent.rglob("escape.txt"))
    assert "sync.zip: 0 files extracted, 8 already present" in prepare(folder)


def test_frames_times_and_poses(sequence):
    assert sequence.frames == [0, 1, 3]
    np.testing.assert_allclose(sequence.times, [0, 0.1, 0.2, 0.3], atol=1e-9)
    np.testing.assert_allclose(sequence.poses[0], np.eye(4), atol=1e-12)
    # The IMU moves by SPEED per frame; its offset from the LiDAR turns with it.
    imu = sequence.poses @ imu_to_velo()
    steps = np.linalg.norm(np.diff(imu[:, :3, 3], axis=0), axis=1)
    np.testing.assert_allclose(steps, SPEED, rtol=1e-4)
    yaw = np.arctan2(sequence.poses[:, 1, 0], sequence.poses[:, 0, 0])
    np.testing.assert_allclose(yaw, YAW_STEP * np.arange(4), atol=1e-9)


def test_axes_of_the_pose_convention():
    record = np.zeros((2, 30))
    record[:, 0] = LATITUDE
    record[1, 1] = np.rad2deg(10 / (EARTH_RADIUS * np.cos(np.deg2rad(LATITUDE))))
    record[1, 2], record[1, 5] = 3.0, np.pi / 2
    pose = imu_poses(record)[1]
    np.testing.assert_allclose(pose[:3, 3], [10, 0, 3], atol=1e-6)  # east and up
    np.testing.assert_allclose(pose[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-12)  # faces north


def test_static_objects_stay_in_place_and_ground_is_removed(sequence):
    _, car = world_scene()
    for frame in sequence:
        assert len(frame.occupied) == len(car)
        np.testing.assert_allclose(frame.occupied, car, atol=1e-3)
        np.testing.assert_allclose(frame.ground[:, 2], -SENSOR_HEIGHT, atol=1e-3)
        labels = frame.labelled_points()[1]
        assert (labels == 1).sum() == len(car)
        assert (labels == -1).sum() == len(frame.free) > 0


def test_free_points_lie_in_front_of_returns_and_within_range(sequence, config):
    frame = sequence.frame(1)
    local = transform_points(invert_transform(frame.pose), frame.free)
    distances = np.linalg.norm(local, axis=1)
    returns = sequence.scan(1)
    ranges = np.linalg.norm(returns, axis=1)
    # Every free point shares its direction with one return, and is closer.
    tree = cKDTree(returns / ranges[:, None])
    mismatch, ray = tree.query(local / distances[:, None])
    assert mismatch.max() < 1e-6
    limits = np.minimum(ranges[ray] - config.free_space.margin, config.max_range)
    assert np.all(distances < limits + 1e-6)


def test_range_limits(sequence, config):
    short = replace(config, min_range=5.0, max_range=9.0)
    frame = KittiSequence(sequence.path.parents[1], DATE, DRIVE, short).frame(0)
    assert len(frame.occupied) == 0  # the car is 10 m away
    ranges = np.linalg.norm(frame.ground, axis=1)
    assert ranges.min() >= 5 - 1e-6
    assert ranges.max() <= 9 + 1e-6
    # Rays to farther returns are free up to the maximum range.
    assert np.linalg.norm(frame.free, axis=1).max() > 9 - config.free_space.spacing


def test_frames_are_reproducible(sequence):
    np.testing.assert_array_equal(sequence.frame(3).free, sequence.frame(3).free)


def test_tracklet_boxes_contain_the_car_and_do_not_move(sequence):
    (car,) = sequence.tracklets()
    assert (car.kind, car.size, car.first_frame) == ("Car", (4.2, 2.2, 1.5), 1)
    assert [car.is_labelled(k) for k in range(5)] == [False, True, True, True, False]
    local = transform_points(invert_transform(sequence.poses[3]), sequence.frame(3).occupied)
    assert car.contains(local, 3).all()
    assert not car.contains(local + [0, 0, 1.6], 3).any()
    world = car.world_positions(sequence.poses)
    np.testing.assert_allclose(world, np.tile([12, 0, -SENSOR_HEIGHT], (3, 1)), atol=1e-6)
    with pytest.raises(ValueError, match="not labelled"):
        car.contains(local, 0)


def test_missing_sequence_is_reported(data, config):
    with pytest.raises(FileNotFoundError):
        KittiSequence(data[0] / "raw", DATE, "9999", config)


def test_ground_fit_handles_slopes_noise_and_large_walls():
    config = GroundConfig(0.15, 0.3, 10.0, 200, 5000)
    rng = np.random.default_rng(1)
    xy = rng.uniform(-30, 30, (6000, 2))
    slope = np.tan(np.deg2rad(4))
    ground = np.column_stack([xy, slope * xy[:, 0] - 1.7 + rng.normal(0, 0.02, 6000)])
    side, height = rng.uniform(-30, 30, 6000), rng.uniform(0.5, 6, 6000)
    wall = np.column_stack([side, np.full(6000, 8.0), slope * side - 1.7 + height])
    plane = fit_ground_plane(np.concatenate([ground, wall]), config, rng)
    expected = np.array([-slope, 0, 1]) / np.hypot(slope, 1)
    np.testing.assert_allclose(plane.normal, expected, atol=0.01)
    mask = ground_mask(np.concatenate([ground, wall]), config, rng)
    assert mask[:6000].all()
    assert not mask[6000:].any()


def test_ground_fit_rejects_scans_without_ground():
    config = GroundConfig(0.15, 0.3, 10.0, 200, 5000)
    rng = np.random.default_rng(2)
    wall = np.column_stack([rng.uniform(-9, 9, 500), np.full(500, 5.0), rng.uniform(0, 9, 500)])
    with pytest.raises(ValueError, match="horizontal plane"):
        fit_ground_plane(wall, config, rng)


def test_split_gives_disjoint_rays(sequence):
    train, test = sequence.split(1, 0.25)
    whole = sequence.frame(1)

    def rows(frame):
        return {tuple(p) for p in np.concatenate([frame.occupied, frame.ground]).round(6)}

    assert not rows(train) & rows(test)
    assert rows(train) | rows(test) == rows(whole)
    assert 0.15 < len(rows(test)) / len(rows(whole)) < 0.35


def test_parked_object_has_no_net_speed(sequence):
    assert sequence.tracklets()[0].net_speed(sequence) < 1e-3

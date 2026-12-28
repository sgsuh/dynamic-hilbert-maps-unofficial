from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from dhm.synthetic import NO_HIT, Box, FreeSpaceSampling, Lidar, SyntheticScene

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "synthetic_2d.yaml"


def make_scene(*boxes, fov=np.pi, n_beams=181, noise=0.0, max_range=30.0):
    lidar = Lidar((0.0, 0.0), 0.0, fov, n_beams, max_range, noise)
    return SyntheticScene(boxes, lidar, FreeSpaceSampling(0.5, 0.1), dt=0.1, n_frames=10)


@pytest.fixture
def scene():
    return SyntheticScene.from_yaml(CONFIG)


def test_ranges_to_a_wall_match_the_closed_form():
    frame = make_scene(Box("wall", (5.0, 0.0), (0.2, 100.0)), fov=np.pi / 2).frame(0)
    angles = np.linspace(-np.pi / 4, np.pi / 4, 181)
    np.testing.assert_allclose(frame.ranges, 4.9 / np.cos(angles))
    np.testing.assert_allclose(frame.occupied[:, 0], 4.9)


def test_range_to_a_rotated_box_and_a_box_behind_the_sensor():
    rotated = Box("rotated", (5.0, 0.0), (2.0, 2.0), heading=np.pi / 4)
    behind = Box("behind", (-3.0, 0.0), (1.0, 1.0))
    frame = make_scene(rotated, behind).frame(0)
    assert frame.ranges[90] == pytest.approx(5 - np.sqrt(2))
    assert set(frame.object_ids) == {0, NO_HIT}


def test_nearer_box_occludes_the_farther_one():
    near = Box("near", (3.0, 0.0), (1.0, 4.0))
    far = Box("far", (10.0, 0.0), (1.0, 2.0))
    assert 1 not in make_scene(near, far).frame(0).object_ids
    assert 0 in make_scene(far).frame(0).object_ids


def test_objects_beyond_the_maximum_range_are_not_returned():
    frame = make_scene(Box("wall", (5.0, 0.0), (0.2, 100.0)), max_range=4.0).frame(0)
    assert not frame.hit.any()
    assert np.all(frame.ranges == 4.0)
    assert len(frame.occupied) == 0


def test_range_noise_has_the_requested_spread():
    wall = Box("wall", (5.0, 0.0), (0.2, 100.0))
    noisy = make_scene(wall, fov=1.0, n_beams=20001, noise=0.05).frame(0)
    clean = make_scene(wall, fov=1.0, n_beams=20001).frame(0)
    error = noisy.ranges - clean.ranges
    assert error.mean() == pytest.approx(0, abs=0.002)
    assert error.std() == pytest.approx(0.05, rel=0.05)


def test_free_points_have_the_requested_spacing_and_margin():
    frame = make_scene(Box("wall", (5.0, 0.0), (0.2, 100.0)), fov=0.0, n_beams=1).frame(0)
    distances = np.linalg.norm(frame.free, axis=1)
    np.testing.assert_allclose(np.diff(distances), 0.5)
    assert 0 <= distances[0] < 0.5
    assert 4.8 - 0.5 <= distances[-1] < 4.8


def test_state_corners_and_occupancy_follow_the_motion():
    box = Box("box", (1.0, 2.0), (4.0, 2.0), heading=0.0, velocity=(3.0, -1.0), yaw_rate=np.pi / 4)
    np.testing.assert_allclose(box.state(2.0), [7, 0, np.pi / 2, 3, -1, np.pi / 4])
    # After a quarter turn, the 4 m side is vertical.
    np.testing.assert_allclose(np.ptp(box.corners(2.0), axis=0), [2, 4])
    points = np.array([[7.0, 1.9], [8.9, 0.0], [1.0, 2.0]])
    assert box.contains(points, 2.0).tolist() == [True, False, False]


def test_sensor_inside_an_object_is_rejected():
    with pytest.raises(ValueError, match="inside an object"):
        make_scene(Box("box", (0.0, 0.0), (1.0, 1.0))).frame(0)


def test_frames_are_reproducible_and_depend_on_seed_and_index(scene):
    first = scene.frame(3)
    np.testing.assert_array_equal(first.ranges, scene.frame(3).ranges)
    np.testing.assert_array_equal(first.free, scene.frame(3).free)
    assert not np.array_equal(first.ranges, replace(scene, seed=1).frame(3).ranges)
    assert not np.array_equal(first.ranges, scene.frame(4).ranges)


def test_labels_agree_with_true_occupancy_in_every_frame(scene):
    noiseless = replace(scene, lidar=replace(scene.lidar, range_noise_std=0.0))
    for frame in noiseless:
        points, labels = frame.labelled_points()
        assert len(points) == len(labels)
        # Returns lie on a surface, so allow for rounding there.
        for i, box in enumerate(scene.objects):
            grown = replace(box, size=(box.size[0] + 2e-6, box.size[1] + 2e-6))
            returns = frame.occupied[frame.object_ids[frame.hit] == i]
            assert grown.contains(returns, frame.time).all()
        assert not noiseless.is_occupied(points[labels == -1], frame.time).any()


def test_default_scene_has_moving_vehicles_and_occlusion(scene):
    vehicles = [i for i, box in enumerate(scene.objects) if box.is_dynamic]
    assert [scene.objects[i].name for i in vehicles] == ["vehicle_1", "vehicle_2"]
    counts = np.array([[np.sum(f.object_ids == i) for i in vehicles] for f in scene])
    assert (counts[0] > 0).all()
    # Vehicle 1 disappears completely behind the obstacle and then reappears.
    hidden = np.flatnonzero(counts[:, 0] == 0)
    np.testing.assert_array_equal(hidden, [19, 20, 21])
    assert counts[-1, 0] > 0


@pytest.mark.parametrize("name", ["synthetic_2d.yaml", "synthetic_2d_far.yaml"])
def test_vehicles_never_overlap_other_objects(name):
    scene = SyntheticScene.from_yaml(CONFIG.with_name(name))
    for index in range(scene.n_frames):
        time = index * scene.dt
        for i, box in enumerate(scene.objects):
            if not box.is_dynamic:
                continue
            others = [other for j, other in enumerate(scene.objects) if j != i]
            edge = np.linspace(box.corners(time), np.roll(box.corners(time), -1, axis=0), 200)
            for other in others:
                assert not other.contains(edge.reshape(-1, 2), time).any(), (index, other.name)


def test_labelled_points_can_be_split_by_beam(scene):
    frame = scene.frame(0)
    mask = np.arange(len(frame.ranges)) % 5 == 0
    (_, all_labels), (kept, kept_labels), (_, rest) = (
        frame.labelled_points(),
        frame.labelled_points(mask),
        frame.labelled_points(~mask),
    )
    assert len(kept_labels) + len(rest) == len(all_labels)
    assert np.sum(kept_labels == 1) == np.sum(frame.hit & mask)
    # Every kept point lies on one of the selected rays.
    offsets = kept - frame.origin
    x, y = frame.directions[mask].T
    cross = np.abs(offsets[:, :1] * y - offsets[:, 1:] * x)
    assert cross.min(axis=1).max() < 1e-9


def test_free_space_can_be_limited_to_some_beams(scene):
    full, sparse = scene.frame(0), replace(scene, n_free_beams=20).frame(0)
    np.testing.assert_array_equal(full.occupied, sparse.occupied)
    assert len(np.unique(sparse.free_beams)) <= 20
    # Every free point still lies on the beam it is assigned to.
    offsets = sparse.free - sparse.origin
    np.testing.assert_allclose(
        offsets / np.linalg.norm(offsets, axis=1, keepdims=True),
        sparse.directions[sparse.free_beams],
        atol=1e-9,
    )
    with pytest.raises(ValueError, match="n_free_beams"):
        replace(scene, n_free_beams=0)

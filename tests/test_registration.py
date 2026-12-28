from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from dhm.association import compare_places
from dhm.motion import MotionConfig, MotionEvidence, estimate_motion
from dhm.registration import (
    IcpConfig,
    RigidTransform,
    fit_rigid,
    fit_rigid_sparse,
    shrink,
    sparse_icp,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "motion.yaml"


@pytest.fixture
def config():
    return MotionConfig.from_yaml(CONFIG)


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def l_shape(length=4.0, width=2.0, spacing=0.17):
    side, front = np.arange(0, length, spacing), np.arange(spacing, width, spacing)
    return np.concatenate(
        [np.stack([side, 0 * side], axis=1), np.stack([0 * front + length, front], axis=1)]
    )


def motion_of(points, angle, shift):
    """Rotate about the centroid, then shift."""
    center = points.mean(axis=0)
    turn = rotation(angle)
    return RigidTransform(turn, center + shift - turn @ center)


@pytest.mark.parametrize("p", [0.3, 0.7, 1.0])
def test_shrink_matches_a_brute_force_minimum(p):
    penalty, grid = 10.0, np.linspace(0, 3, 300001)
    sizes = np.concatenate([np.linspace(0.01, 1, 60), [2.5]])
    direction = np.array([0.6, -0.8])
    result = shrink(sizes[:, None] * direction, p, penalty)
    for size, vector in zip(sizes, result, strict=True):
        costs = grid**p + penalty / 2 * (grid - size) ** 2
        length = vector @ direction
        cost = max(length, 0) ** p + penalty / 2 * (length - size) ** 2
        np.testing.assert_allclose(vector, length * direction, atol=1e-12)
        assert cost <= costs.min() + 1e-6


def test_least_squares_fit_recovers_a_transform_without_reflection():
    points = np.random.default_rng(0).normal(size=(20, 3))
    turn, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))
    turn *= np.sign(np.linalg.det(turn))
    truth = RigidTransform(turn, np.array([1.0, -2.0, 0.5]))
    result = fit_rigid(points, truth.apply(points))
    np.testing.assert_allclose(result.rotation, truth.rotation, atol=1e-12)
    np.testing.assert_allclose(result.translation, truth.translation, atol=1e-12)
    mirrored = fit_rigid(points, points * [1, 1, -1])
    assert np.linalg.det(mirrored.rotation) == pytest.approx(1)


def test_sparse_fit_ignores_outliers_that_bias_least_squares():
    rng = np.random.default_rng(0)
    points = rng.uniform(-2, 2, (50, 2))
    truth = motion_of(points, 0.1, [0.3, -0.2])
    target = truth.apply(points)
    target[:10] += [3.0, 1.0]
    config = IcpConfig("identity", 1.0, 10, max_iterations=1, admm_iterations=300, tolerance=1e-6)

    def error(result):
        return np.linalg.norm(result.apply(points) - truth.apply(points), axis=1).max()

    assert error(fit_rigid(points, target)) > 0.5
    assert error(fit_rigid_sparse(points, target, config)) < 1e-3


@pytest.mark.parametrize("angle, shift", [(0.0, (0.45, 0.0)), (0.05, (0.3, -0.3))])
def test_icp_recovers_the_motion_of_an_l_shaped_object(config, angle, shift):
    points = l_shape() + [8.0, -3.0]
    truth = motion_of(points, angle, np.array(shift))
    result = sparse_icp(points, truth.apply(points), config.icp)
    center = points.mean(axis=0)
    np.testing.assert_allclose(result.displacement(center), shift, atol=0.02)
    assert result.yaw == pytest.approx(angle, abs=0.01)


def test_icp_from_the_identity_recovers_a_shift_below_the_cluster_spacing(config):
    points = l_shape()
    icp = replace(config.icp, initialization="identity")
    result = sparse_icp(points, points + [0.05, 0.03], icp)
    np.testing.assert_allclose(result.displacement(points.mean(axis=0)), [0.05, 0.03], atol=0.005)


def test_displacement_does_not_depend_on_the_world_origin(config):
    points = l_shape()
    truth = motion_of(points, 0.05, np.array([0.2, 0.1]))
    results = []
    for origin in ([0.0, 0.0], [100.0, 50.0]):
        moved = points + origin
        transform = sparse_icp(moved, truth.apply(points) + origin, config.icp)
        results.append((transform.displacement(moved.mean(axis=0)), transform.translation))
    np.testing.assert_allclose(results[0][0], results[1][0], atol=1e-6)
    assert np.linalg.norm(results[0][1] - results[1][1]) > 1


def test_estimate_motion_handles_moving_static_and_vanishing_objects(config):
    vehicle, wall, vanishing = l_shape(), l_shape() + [0, 10], l_shape() + [50, 50]
    source = np.concatenate([vehicle, wall, vanishing])
    target = np.concatenate([wall, vehicle + [0.3, 0.1]])
    association, transforms = estimate_motion(
        source, config.segment(source, 0.25), target, config.segment(target, 0.25), config
    )
    assert association.target.tolist() == [1, 0, -1]
    shift = transforms[0].displacement(vehicle.mean(axis=0))
    np.testing.assert_allclose(shift, [0.3, 0.1], atol=0.02)
    np.testing.assert_allclose(transforms[1].displacement(wall.mean(axis=0)), 0, atol=1e-6)
    assert transforms[2] is None


def test_invalid_inputs_are_rejected(config):
    with pytest.raises(ValueError, match="non-empty"):
        sparse_icp(np.empty((0, 2)), np.zeros((1, 2)), config.icp)
    with pytest.raises(ValueError, match="p must be"):
        replace(config.icp, p=1.5)
    with pytest.raises(ValueError, match="initialization"):
        replace(config.icp, initialization="random")


def test_grouped_matching_recovers_the_motion_of_a_split_object(config):
    x = np.arange(0, 4, 0.2)
    side = np.stack([x, np.zeros(len(x))], axis=1)
    front = np.stack([np.full(8, 4.0), np.arange(0, 1.6, 0.2)], axis=1)
    source = np.concatenate([side, front])
    target = source + [0.45, 0]
    whole, split = np.zeros(len(source), dtype=int), (x < 0.7).astype(int)
    split = np.concatenate([split, np.zeros(8, dtype=int)])

    grouped = replace(config, matching="grouped")
    _, transforms = estimate_motion(source, whole, target, split, grouped)
    np.testing.assert_allclose(
        transforms[0].displacement(source.mean(axis=0)), [0.45, 0], atol=0.02
    )
    # Backwards, both parts follow the motion of the whole object.
    _, transforms = estimate_motion(target, split, source, whole, grouped)
    for transform in transforms:
        np.testing.assert_allclose(
            transform.displacement(target.mean(axis=0)), [-0.45, 0], atol=0.02
        )


def test_moving_share_separates_hidden_from_vacated_places(config):
    wall = np.stack([np.arange(0, 6, 0.2), np.zeros(30)], axis=1)
    visible = wall[10:]  # the rest is hidden in the second frame
    objects = np.zeros(30, dtype=int), np.zeros(20, dtype=int)
    nothing, vacated = np.empty((0, 2)), wall[:10] + [0, 0.05]
    checked = replace(config, moving_share=0.05)

    def evidence(free):
        left = MotionEvidence(objects[0], *compare_places(wall, visible, free, 0.25))
        entered = MotionEvidence(objects[1], *compare_places(visible, wall, nothing, 0.25))
        return [left], [entered]

    def shift(motion_config, free):
        _, transforms = estimate_motion(
            wall, objects[0], visible, objects[1], motion_config, evidence(free)
        )
        return np.linalg.norm(transforms[0].displacement(wall.mean(axis=0)))

    assert shift(config, nothing) > 0.3
    assert shift(checked, nothing) == 0
    assert shift(checked, vacated) == pytest.approx(shift(config, vacated))
    # Two thirds of the places are still occupied, and all of those seen now were before.
    confirmed = replace(checked, resting_share=0.9)
    assert shift(confirmed, nothing) == 0
    with pytest.raises(ValueError, match="moving_share"):
        estimate_motion(wall, objects[0], visible, objects[1], checked)


def test_resting_share_does_not_hold_objects_without_evidence(config):
    # The object leaves its place, but no free space was observed anywhere.
    source = np.stack([np.arange(0, 2, 0.2), np.zeros(10)], axis=1)
    target, objects, nothing = source + [0, 0.6], np.zeros(10, dtype=int), np.empty((0, 2))
    moved = (
        [MotionEvidence(objects, *compare_places(source, target, nothing, 0.25))],
        [MotionEvidence(objects, *compare_places(target, source, nothing, 0.25))],
    )
    same = (
        [MotionEvidence(objects, *compare_places(source, source, nothing, 0.25))],
        [MotionEvidence(objects, *compare_places(target, target, nothing, 0.25))],
    )

    def shift(evidence, **options):
        options = replace(config, moving_share=0.05, **options)
        _, transforms = estimate_motion(source, objects, target, objects, options, evidence)
        return transforms[0].displacement(source.mean(axis=0))

    np.testing.assert_allclose(shift(moved), [0, 0])
    np.testing.assert_allclose(shift(moved, resting_share=0.8), [0, 0.6], atol=0.02)
    np.testing.assert_allclose(shift(same, resting_share=0.8), [0, 0])
    # A single earlier frame that does not confirm the places is enough.
    both = same[0] + moved[0], same[1] + moved[1]
    np.testing.assert_allclose(shift(both, resting_share=0.8), [0, 0.6], atol=0.02)
    with pytest.raises(ValueError, match="resting_share"):
        replace(config, resting_share=0.8)

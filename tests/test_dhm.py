from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from dhm.dhm import STATIC, DhmConfig, DynamicHilbertMap
from dhm.hilbert_map import StaticMapConfig
from dhm.motion import MotionConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DT = 0.1


def make_map(noise=None, **overrides):
    motion = MotionConfig.from_yaml(CONFIGS / "motion.yaml")
    model = replace(motion.motion_model, process_noise=noise, observation_noise=noise)
    return DynamicHilbertMap(
        StaticMapConfig.from_yaml(CONFIGS / "static_map.yaml"),
        # The default link distance would split the test object into several.
        replace(motion, motion_model=model, link_distance_ratio=2.0),
        replace(DhmConfig.from_yaml(CONFIGS / "dhm.yaml"), **overrides),
    )


def frame(x, visible=True):
    """An L-shaped object with its corner at (x, 0), and free space far from it."""
    rng = np.random.default_rng(0)
    side = np.stack([np.arange(x - 3, x, 0.05), np.zeros(60)], axis=1)
    front = np.stack([np.full(30, x), np.arange(0, 1.5, 0.05)], axis=1)
    occupied = np.concatenate([side, front]) if visible else np.empty((0, 2))
    free = rng.uniform([-4, -6], [8, -2], (2000, 2))
    labels = np.concatenate([np.ones(len(occupied)), -np.ones(len(free))])
    return np.concatenate([occupied, free]), labels


def track_object(dynamic, positions):
    rng = np.random.default_rng(1)
    for x in positions:
        dynamic.update(*frame(x), DT, rng)
    return rng


def test_first_frame_creates_one_model_per_object_and_none_for_free_space():
    dynamic = make_map()
    track_object(dynamic, [0.0])
    state = dynamic.accumulated
    assert list(state.models) == [0]
    assert set(state.tracks) == {STATIC, 0}
    np.testing.assert_array_equal(state.models[0].covariance, 0)
    assert dynamic.predict(np.array([[-1.5, 0.0]]))[0] > 0.7
    assert dynamic.predict(np.array([[2.0, -4.0]]))[0] < 0.3
    assert dynamic.predict(np.array([[50.0, 50.0]]))[0] == 0.5


def test_moving_object_keeps_its_track_and_is_predicted_ahead():
    dynamic = make_map(noise=1e-4)
    track_object(dynamic, 0.2 * np.arange(6))
    state = dynamic.accumulated
    assert list(state.models) == [0]
    velocity = state.models[0].state[3:5]
    np.testing.assert_allclose(velocity, [2, 0], atol=0.25)
    future = dynamic.forecast(10, DT)
    own, static = state.tracks == 0, state.tracks == STATIC
    shift = future.clusters.means - state.clusters.means
    np.testing.assert_allclose(shift[own], np.tile(velocity, (own.sum(), 1)), atol=1e-9)
    np.testing.assert_array_equal(shift[static], 0)
    np.testing.assert_array_equal(future.weights[static], state.weights[static])


def test_forecast_spreads_and_fades_objects_without_changing_the_map():
    dynamic = make_map(noise=1e-3)
    track_object(dynamic, 0.2 * np.arange(4))
    before = dynamic.accumulated
    own = before.tracks == 0
    strength, spread = [], []
    for steps in range(4):
        future = dynamic.forecast(steps, DT)
        strength.append(np.abs(future.weights[own]).sum())
        spread.append(future.models[0].covariance[0, 0])
    assert np.all(np.diff(strength) < 0)
    assert np.all(np.diff(spread) > 0)
    assert dynamic.accumulated is before


def test_unobserved_object_moves_on_and_a_new_one_gets_a_new_model():
    dynamic = make_map(noise=1e-4)
    rng = track_object(dynamic, 0.2 * np.arange(6))
    before = dynamic.accumulated
    points, labels = frame(0, visible=False)
    other = np.stack([np.arange(20, 22, 0.05), np.zeros(40)], axis=1)
    dynamic.update(np.concatenate([other, points]), np.concatenate([np.ones(40), labels]), DT, rng)
    after = dynamic.accumulated
    assert list(after.models) == [0, 1]
    own = before.tracks == 0
    moved = after.clusters.means[after.tracks == 0].mean(axis=0)
    expected = before.clusters.means[own].mean(axis=0) + before.models[0].state[3:5] * DT
    np.testing.assert_allclose(moved, expected, atol=1e-9)


def test_repeated_frames_do_not_duplicate_hinges():
    dynamic = make_map()
    rng = track_object(dynamic, [0.0])
    count = len(dynamic.accumulated.weights)
    for _ in range(3):
        dynamic.update(*frame(0.0), DT, rng)
    assert len(dynamic.accumulated.weights) < 1.6 * count


def test_density_check_options_differ_where_an_object_enters_free_space():
    rng, counts = np.random.default_rng(0), {}
    for option in ("all", "same_class"):
        dynamic = make_map(density_check=option)
        free = np.stack(np.meshgrid(np.arange(0, 2, 0.05), np.arange(0, 2, 0.05)), -1)
        free = free.reshape(-1, 2)
        dynamic.update(free, -np.ones(len(free)), DT, rng)
        wall = np.stack([np.arange(0.1, 1.9, 0.02), np.ones(90)], axis=1)
        dynamic.update(wall, np.ones(90), DT, rng)
        counts[option] = np.sum(dynamic.accumulated.tracks != STATIC)
    assert counts["same_class"] > counts["all"]


def test_incremental_decay_depends_only_on_the_final_uncertainty():
    dynamic = make_map(noise=1e-3, weight_decay="incremental")
    track_object(dynamic, [0.0])
    state = dynamic.accumulated  # P = 0 after the first frame
    own = state.tracks == 0
    future = dynamic.forecast(5, DT)
    location = future.models[0].covariance[:2, :2]
    covariances = state.clusters.covariances[own]
    rho = np.linalg.det(covariances) / np.linalg.det(covariances + location)
    np.testing.assert_allclose(future.weights[own], rho * state.weights[own])


def test_misuse_is_rejected():
    with pytest.raises(RuntimeError, match="not been updated"):
        make_map().predict(np.zeros((1, 2)))
    with pytest.raises(ValueError, match="weight_decay"):
        make_map(weight_decay="none")
    with pytest.raises(ValueError, match="density_check"):
        make_map(density_check="none")
    dynamic = make_map()
    track_object(dynamic, [0.0])
    with pytest.raises(ValueError, match="non-negative"):
        dynamic.predict(np.zeros((1, 2)), -1, DT)

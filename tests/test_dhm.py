from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from dhm.clustering import Clusters
from dhm.dhm import STATIC, AccumulatedMap, DhmConfig, DynamicHilbertMap
from dhm.hilbert_map import StaticMapConfig
from dhm.motion import MotionConfig
from dhm.motion_model import MotionModel

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DT = 0.1


def make_map(noise=None, initial_velocity="rest", **overrides):
    motion = MotionConfig.from_yaml(CONFIGS / "motion.yaml")
    model = replace(
        motion.motion_model,
        process_noise=noise,
        observation_noise=noise,
        initial_velocity=initial_velocity,
    )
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


def test_new_object_can_start_at_its_first_measured_velocity():
    speeds = {}
    for option in ("rest", "measured"):
        dynamic, rng = make_map(noise=1e-3, initial_velocity=option), np.random.default_rng(1)
        dynamic.update(*frame(0.0, visible=False), DT, rng)
        for x in (0.0, 0.2):
            dynamic.update(*frame(x), DT, rng)
        (model,) = dynamic.accumulated.models.values()
        speeds[option] = model.state[3]
    assert speeds["measured"] == pytest.approx(2, abs=0.25)
    assert speeds["rest"] == pytest.approx(speeds["measured"] / 2)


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


def test_each_object_moves_with_its_own_model():
    # The hinges of the objects are mixed, and the model of track 4 has none.
    tracks = np.array([5, STATIC, 2, 5, 2, STATIC])
    means = np.arange(12.0).reshape(6, 2)
    velocities = {2: [1.0, 0.0], 4: [9.0, 9.0], 5: [0.0, -2.0]}
    models = {
        track: MotionModel(np.array([0, 0, 0, *velocity, 0]), np.zeros((6, 6)))
        for track, velocity in velocities.items()
    }
    clusters = Clusters(means, np.tile(np.eye(2), (6, 1, 1)))
    state = AccumulatedMap(clusters, np.ones(6), tracks, models)
    motion = MotionConfig.from_yaml(CONFIGS / "motion.yaml")
    moved = state.advance({}, 0.5, 0.25, motion, "paper")
    shifts = np.array([[0, -1], [0, 0], [0.5, 0], [0, -1], [0.5, 0], [0, 0]])
    np.testing.assert_allclose(moved.clusters.means, means + shifts)
    np.testing.assert_array_equal(moved.weights < 1, tracks != STATIC)
    np.testing.assert_array_equal(state.clusters.means, np.arange(12.0).reshape(6, 2))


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


def vehicle_heading_into_free_space(**overrides):
    """An object moving 0.4 m per frame towards space observed as free."""
    dynamic = make_map(noise=1e-4, weight_decay="incremental", **overrides)
    rng = np.random.default_rng(2)
    grid = np.stack(np.meshgrid(np.arange(-4, 8, 0.1), np.arange(-1, 3, 0.1)), -1).reshape(-1, 2)
    for x in 0.4 * np.arange(5):
        points, _ = frame(x)
        occupied = points[:90]
        gap = np.abs(grid[:, None] - occupied).max(axis=2).min(axis=1)
        free = grid[(gap > 0.1) & ~((grid[:, 0] < x) & (grid[:, 1] > 0))]
        labels = np.concatenate([np.ones(90), -np.ones(len(free))])
        dynamic.update(np.concatenate([occupied, free]), labels, DT, rng)
    return dynamic


def test_free_space_options_let_objects_enter_observed_free_space():
    # One object hinge at x = 0 moves 1 m per step. Free hinges lie at x = 3,
    # where it arrives after three steps, and at x = 10, which it never reaches.
    means = np.array([[0.0, 0.0], [3.0, 0.0], [10.0, 0.0]])
    clusters = Clusters(means, np.tile(0.04 * np.eye(2), (3, 1, 1)))
    model = MotionModel(np.array([0, 0, 0, 10.0, 0, 0]), np.zeros((6, 6)))
    state = AccumulatedMap(
        clusters, np.array([2.0, -3.0, -3.0]), np.array([0, STATIC, STATIC]), {0: model}
    )

    def predict(**options):
        dynamic = make_map(noise=1e-9, **options)
        dynamic.accumulated = state
        return dynamic.predict(means[1:], 3, DT)

    literal = predict()
    np.testing.assert_allclose(literal, expit([2.0 - 3.0, -3.0]), rtol=1e-3)
    yielding = predict(free_yields=True)
    np.testing.assert_allclose(yielding, expit([2.0, -3.0]), rtol=1e-3)
    faded = predict(free_half_life=1.0)
    np.testing.assert_allclose(faded, expit([2.0 - 3 / 8, -3 / 8]), rtol=1e-3)


def test_free_space_options_only_change_free_hinges_of_forecasts():
    literal = vehicle_heading_into_free_space()
    options = {"free_half_life": 2.0, "free_yields": True}
    dynamic = vehicle_heading_into_free_space(**options)
    np.testing.assert_array_equal(dynamic.accumulated.weights, literal.accumulated.weights)
    np.testing.assert_array_equal(dynamic.forecast(0, DT).weights, literal.accumulated.weights)
    changed, reference = dynamic.forecast(4, DT), literal.forecast(4, DT)
    free = reference.tracks == STATIC
    np.testing.assert_array_equal(changed.weights[~free], reference.weights[~free])
    ratio = changed.weights[free] / reference.weights[free]
    assert ratio.max() == pytest.approx(0.25)  # two half-lives where no object arrives
    assert ratio.min() < 0.05  # almost nothing is left where the object arrives


def test_free_space_does_not_yield_to_an_object_that_stays():
    dynamic = make_map(noise=1e-6, free_yields=True)
    track_object(dynamic, [0.0] * 4)
    free = dynamic.accumulated.tracks == STATIC
    weights = dynamic.accumulated.weights[free]
    np.testing.assert_allclose(dynamic.forecast(3, DT).weights[free], weights, rtol=0.05)


@pytest.mark.parametrize("resting_share", [None, 0.8])
@pytest.mark.parametrize("speed", [1.0, 2.0, 4.0])
def test_motion_options_track_slow_and_fast_objects(speed, resting_share):
    dynamic = make_map(noise=1e-3)
    dynamic.motion = replace(
        dynamic.motion, matching="grouped", moving_share=0.05, resting_share=resting_share
    )
    rng = np.random.default_rng(1)
    for x in speed * DT * np.arange(10):
        points, labels = frame(x)
        # Free space in front of the object, which it enters.
        ahead = np.stack(np.meshgrid(np.arange(x + 0.3, 8, 0.1), [0.3, 0.7, 1.1]), axis=-1)
        ahead = ahead.reshape(-1, 2)
        points, labels = np.concatenate([points, ahead]), np.append(labels, -np.ones(len(ahead)))
        dynamic.update(points, labels, DT, rng)
    state = dynamic.accumulated
    assert list(state.models) == [0]
    np.testing.assert_allclose(state.models[0].state[3:5], [speed, 0], atol=0.5)

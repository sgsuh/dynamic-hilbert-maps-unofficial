import numpy as np
import pytest

from dhm.clustering import Clusters
from dhm.motion_model import MotionModel, MotionModelConfig, PlanarMotion, wrap_angle

DT, RESOLUTION = 0.1, 0.25


def model_at_rest():
    return MotionModel(np.zeros(6), np.zeros((6, 6)))


def config(observation="velocity", process=None, measurement=None, initial="rest"):
    return MotionModelConfig(observation, process, measurement, initial)


def test_initial_state_uses_the_centroid_and_principal_axis():
    along = np.linspace(-2, 2, 9)[:, None]
    for angle in (0.3, -1.2, np.pi / 2):
        means = [3.0, -1.0] + along * [np.cos(angle), np.sin(angle)]
        clusters = Clusters(means, np.tile(0.01 * np.eye(2), (9, 1, 1)))
        model = MotionModel.from_clusters(clusters)
        np.testing.assert_allclose(model.state[:2], [3, -1])
        assert np.sin(model.state[2] - angle) == pytest.approx(0, abs=1e-9)
        assert -np.pi / 2 < model.state[2] <= np.pi / 2
        np.testing.assert_array_equal(model.state[3:], 0)
        np.testing.assert_array_equal(model.covariance, 0)


def test_one_filter_step_matches_hand_computed_values():
    # P = 0, so predicting gives P = q I and the velocity gain is q / (q + r).
    measured = PlanarMotion(np.array([0.4, 0.0]), 0.02)
    model, applied = model_at_rest().step(measured, DT, RESOLUTION, config(measurement=0.75))
    np.testing.assert_allclose(model.state, [0, 0, 0, 0.25 * 4, 0, 0.25 * 0.2])
    np.testing.assert_allclose(model.covariance, np.diag([0.25] * 3 + [0.1875] * 3))
    assert applied is measured


@pytest.mark.parametrize("observation", ["velocity", "position"])
def test_velocity_converges_for_constant_motion(observation):
    truth = np.array([4.5, -1.0, 0.3])
    measured = PlanarMotion(truth[:2] * DT, truth[2] * DT)
    model = model_at_rest()
    for _ in range(400):
        model, _ = model.step(measured, DT, RESOLUTION, config(observation))
    np.testing.assert_allclose(model.state[3:], truth, rtol=1e-6)
    predicted, applied = model.step(None, DT, RESOLUTION, config(observation))
    np.testing.assert_allclose(applied.displacement, truth[:2] * DT, rtol=1e-6)
    np.testing.assert_allclose(predicted.state[3:], model.state[3:])


@pytest.mark.parametrize("observation", ["velocity", "position"])
def test_covariance_grows_by_prediction_and_shrinks_by_update(observation):
    model, still = model_at_rest(), PlanarMotion(np.zeros(2), 0.0)
    for _ in range(10):
        predicted, _ = model.step(None, DT, RESOLUTION, config(observation))
        model, _ = model.step(still, DT, RESOLUTION, config(observation))
        difference = np.linalg.eigvalsh(predicted.covariance - model.covariance)
        assert difference.min() > -1e-12
        assert difference.max() > 0
        assert np.linalg.eigvalsh(model.covariance).min() > 0


def test_only_position_observations_bound_the_location_uncertainty():
    still, variances = PlanarMotion(np.zeros(2), 0.0), {}
    for observation in ("velocity", "position"):
        model = model_at_rest()
        history = []
        for _ in range(100):
            model, _ = model.step(still, DT, RESOLUTION, config(observation))
            history.append(model.covariance[0, 0])
        variances[observation] = history
    assert variances["velocity"][-1] - variances["velocity"][-2] >= RESOLUTION - 1e-9
    assert variances["position"][-1] == pytest.approx(variances["position"][-2])


def test_position_update_wraps_the_orientation_innovation():
    start = MotionModel(np.array([0, 0, np.pi - 0.01, 0, 0, 0]), np.eye(6))
    updated = start.update(np.array([0, 0, -np.pi + 0.01]), "position", 1e-9)
    assert updated.state[2] == pytest.approx(np.pi + 0.01, abs=1e-6)
    assert wrap_angle(3 * np.pi / 2) == pytest.approx(-np.pi / 2)


@pytest.mark.parametrize("observation", ["velocity", "position"])
def test_first_measurement_can_set_the_velocity(observation):
    truth = np.array([4.5, -1.0, 0.3])
    motion = PlanarMotion(truth[:2] * DT, truth[2] * DT)
    rest = warm = model_at_rest()
    for _ in range(4):
        rest, _ = rest.step(motion, DT, RESOLUTION, config(observation))
        warm, applied = warm.step(motion, DT, RESOLUTION, config(observation, initial="measured"))
        assert applied is motion
        np.testing.assert_allclose(warm.state[3:], truth)
        assert np.linalg.norm(rest.state[3:]) < np.linalg.norm(truth)
        np.testing.assert_array_equal(warm.covariance, rest.covariance)


def test_only_the_first_measurement_sets_the_velocity():
    options = config(initial="measured")
    first, second = (PlanarMotion(np.array([x, 0.0]), 0.0) for x in (0.4, 0.2))
    model = model_at_rest()
    for _ in range(2):  # not measured yet, so it stays at rest
        model, applied = model.step(None, DT, RESOLUTION, options)
        np.testing.assert_array_equal(applied.displacement, 0)
        np.testing.assert_array_equal(model.state, 0)
    model, _ = model.step(first, DT, RESOLUTION, options)
    assert model.state[3] == pytest.approx(4)
    model, _ = model.step(None, DT, RESOLUTION, options)
    model, _ = model.step(second, DT, RESOLUTION, options)
    assert 2 < model.state[3] < 4


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError, match="observation"):
        config("speed")
    with pytest.raises(ValueError, match="noise"):
        config(process=0.0)
    with pytest.raises(ValueError, match="initial_velocity"):
        config(initial="zero")

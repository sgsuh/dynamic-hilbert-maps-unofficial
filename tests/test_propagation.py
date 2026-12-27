import numpy as np
import pytest

from dhm.clustering import Clusters
from dhm.motion_model import MotionModel, PlanarMotion
from dhm.propagation import decay_factors, effective_covariances, propagate_clusters


def model_with(variance_x, variance_y):
    covariance = np.diag([variance_x, variance_y, 9.0, 9.0, 9.0, 9.0])
    return MotionModel(np.zeros(6), covariance)


@pytest.fixture
def clusters():
    means = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]])
    return Clusters(means, np.array([np.diag([0.04, 0.01])] * 3))


def test_weights_do_not_decay_without_location_uncertainty(clusters):
    moved, weights = propagate_clusters(
        clusters, np.array([1.0, 2.0, -3.0]), PlanarMotion(np.ones(2), 0.7), model_with(0, 0)
    )
    np.testing.assert_allclose(weights, [1, 2, -3])
    np.testing.assert_allclose(moved.means, clusters.means + 1)


def test_decay_is_the_ratio_of_ellipse_areas(clusters):
    model = model_with(0.12, 0.03)
    # Both axes grow by a factor of four in variance.
    np.testing.assert_allclose(decay_factors(clusters.covariances, model), 1 / 16)
    inflated = effective_covariances(clusters.covariances, model)
    np.testing.assert_allclose(inflated[0], np.diag([0.16, 0.04]))
    _, weights = propagate_clusters(clusters, np.ones(3), PlanarMotion(np.zeros(2), 0.0), model)
    np.testing.assert_allclose(weights, 1 / 16)


def test_quarter_turn_rotates_covariances_and_optionally_centers(clusters):
    motion, model = PlanarMotion(np.array([1.0, 0.0]), np.pi / 2), model_with(0, 0)
    moved, _ = propagate_clusters(clusters, np.ones(3), motion, model)
    np.testing.assert_allclose(moved.covariances[0], np.diag([0.01, 0.04]), atol=1e-12)
    np.testing.assert_allclose(moved.means, clusters.means + [1, 0])
    turned, _ = propagate_clusters(clusters, np.ones(3), motion, model, rotate_centers=True)
    np.testing.assert_allclose(turned.means, [[3, -2], [3, 0], [3, 2]], atol=1e-12)


def test_three_dimensional_clusters_move_in_the_plane_only():
    clusters = Clusters(np.array([[1.0, 2.0, 3.0]]), np.diag([0.01, 0.04, 0.09])[None])
    motion, model = PlanarMotion(np.array([0.5, -0.5]), np.pi / 2), model_with(0.04, 0.01)
    moved, weights = propagate_clusters(clusters, np.ones(1), motion, model)
    np.testing.assert_allclose(moved.means, [[1.5, 1.5, 3.0]])
    np.testing.assert_allclose(moved.covariances[0], np.diag([0.04, 0.01, 0.09]), atol=1e-12)
    np.testing.assert_allclose(weights, 1 / 4)

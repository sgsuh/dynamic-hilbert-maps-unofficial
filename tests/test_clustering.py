import numpy as np
import pytest

from dhm.clustering import quick_means


def rng():
    return np.random.default_rng(0)


def test_separated_blobs_give_one_cluster_each_with_sample_statistics():
    centers = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    blobs = [c + rng().normal(0, 0.1, (50, 2)) for c in centers]
    clusters = quick_means(np.concatenate(blobs), 3.0, 3.0, 1, rng())
    assert len(clusters) == 3
    for blob in blobs:
        index = np.linalg.norm(clusters.means - blob.mean(axis=0), axis=1).argmin()
        np.testing.assert_allclose(clusters.means[index], blob.mean(axis=0))
        np.testing.assert_allclose(clusters.covariances[index], np.cov(blob.T))


def test_every_point_is_near_a_cluster_and_density_is_bounded():
    points = rng().uniform(0, 5, (4000, 2))
    clusters = quick_means(points, 0.25, 0.5, 1, rng())
    nearest = np.linalg.norm(points[:, None] - clusters.means, axis=2).min(axis=1)
    # A point is within the inner radius of its seed, and the mean of the
    # cluster is within the outer radius of that seed.
    assert nearest.max() <= 0.75
    # Seeds are over 0.25 apart: disjoint discs of radius 0.125 bound their number.
    assert len(clusters) <= 5.25**2 / (np.pi * 0.125**2)


def test_small_clusters_are_dropped():
    points = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0]])
    assert len(quick_means(points, 1.0, 1.0, 2, rng())) == 1
    clusters = quick_means(points, 1.0, 1.0, 1, rng())
    assert len(clusters) == 2
    single = np.linalg.norm(clusters.means - [5, 5], axis=1).argmin()
    np.testing.assert_array_equal(clusters.covariances[single], np.zeros((2, 2)))


def test_empty_and_three_dimensional_inputs():
    assert quick_means(np.empty((0, 3)), 1.0, 1.0, 1, rng()).covariances.shape == (0, 3, 3)
    clusters = quick_means(rng().normal(size=(100, 3)), 0.5, 1.0, 1, rng())
    assert clusters.covariances.shape == (len(clusters), 3, 3)


@pytest.mark.parametrize("inner, outer, count", [(0.0, 1.0, 1), (2.0, 1.0, 1), (1.0, 1.0, 0)])
def test_invalid_parameters_are_rejected(inner, outer, count):
    with pytest.raises(ValueError):
        quick_means(np.zeros((3, 2)), inner, outer, count, rng())

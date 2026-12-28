import numpy as np
import pytest
from scipy.spatial import cKDTree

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


def cluster_one_seed_at_a_time(points, inner, outer, min_points, rng):
    """Quick-Means as the algorithm is written."""
    tree, available = cKDTree(points), np.ones(len(points), dtype=bool)
    means, covariances = [], []
    for seed in rng.permutation(len(points)):
        if not available[seed]:
            continue
        members = np.array(tree.query_ball_point(points[seed], outer))
        members = members[available[members]]
        cluster = points[members]
        if len(cluster) >= min_points:
            centered = cluster - cluster.mean(axis=0)
            means.append(cluster.mean(axis=0))
            covariances.append(centered.T @ centered / max(len(cluster) - 1, 1))
        available[members[np.linalg.norm(cluster - points[seed], axis=1) <= inner]] = False
    return np.array(means), np.array(covariances)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("inner, outer, count", [(0.25, 0.5, 1), (0.5, 0.5, 2), (0.05, 0.6, 4)])
def test_clusters_are_exactly_those_of_the_sequential_algorithm(dim, inner, outer, count):
    # Later stages are sensitive to rounding, so even that has to match.
    points = rng().uniform(0, 4, (1500, dim))
    points = np.concatenate([points, points[:100], rng().normal(10, 0.2, (200, dim))])
    means, covariances = cluster_one_seed_at_a_time(points, inner, outer, count, rng())
    clusters = quick_means(points, inner, outer, count, rng())
    np.testing.assert_array_equal(clusters.means, means)
    np.testing.assert_array_equal(clusters.covariances, covariances)


def test_small_clusters_are_dropped():
    points = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0]])
    assert len(quick_means(points, 1.0, 1.0, 2, rng())) == 1
    clusters = quick_means(points, 1.0, 1.0, 1, rng())
    assert len(clusters) == 2
    assert len(quick_means(points, 1.0, 1.0, 3, rng())) == 0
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

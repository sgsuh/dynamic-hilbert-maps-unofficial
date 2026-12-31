from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit

from dhm.hilbert_map import (
    HilbertMap,
    StaticMapConfig,
    gaussian_features,
    objective,
    stable_rate,
    train_sgd,
)
from dhm.metrics import f_measure
from dhm.synthetic import SyntheticScene

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def config():
    return StaticMapConfig.from_yaml(CONFIGS / "static_map.yaml")


def random_hinges(rng, count, dim):
    factors = rng.normal(size=(count, dim, dim))
    return rng.uniform(-3, 3, (count, dim)), factors @ factors.mT + 0.1 * np.eye(dim)


@pytest.mark.parametrize("dim", [2, 3])
def test_features_match_the_kernel_definition(dim):
    rng = np.random.default_rng(0)
    means, covariances = random_hinges(rng, 15, dim)
    points = rng.uniform(-6, 6, (200, dim))
    expected = np.empty((200, 15))
    for m in range(15):
        offsets = points - means[m]
        solved = np.linalg.solve(covariances[m], offsets.T).T
        expected[:, m] = np.exp(-0.5 * np.sum(offsets * solved, axis=1))
    exact = gaussian_features(points, means, covariances, cutoff=100.0).toarray()
    np.testing.assert_allclose(exact, expected, atol=1e-12)
    truncated = gaussian_features(points, means, covariances, cutoff=2.0).toarray()
    np.testing.assert_allclose(truncated, np.where(expected >= np.exp(-2), expected, 0), atol=1e-12)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("distance", [0, 1e5])  # of a single point far from all others
def test_features_find_every_point_for_hinges_of_any_size(dim, distance):
    rng = np.random.default_rng(7)
    # Map coordinates far from zero, with some points repeated and some hinges out of reach.
    points = 1000 + rng.uniform(-10, 10, (300, dim))
    points = np.concatenate([points, points[:20], points[:1] + distance])
    means = 1000 + rng.uniform(-30, 30, (100, dim))
    means[:50] = points[:50]
    factors = rng.normal(size=(100, dim, dim)) * 10 ** rng.uniform(-2, 1, (100, 1, 1))
    covariances = factors @ factors.mT + 1e-4 * np.eye(dim)
    offsets = points[:, None] - means
    squared = np.einsum("nmi,mij,nmj->nm", offsets, np.linalg.inv(covariances), offsets)
    expected = np.where(squared <= 16, np.exp(-0.5 * squared), 0)
    features = gaussian_features(points, means, covariances, cutoff=4.0)
    assert (expected.max(axis=0) == 0).any()
    np.testing.assert_allclose(features.toarray(), expected, atol=1e-9)
    assert features.has_canonical_format


@pytest.mark.parametrize("n_hinges", [3, 200])  # fewer and more hinges than parts
def test_threads_do_not_change_the_features(n_hinges):
    rng = np.random.default_rng(8)
    points = rng.uniform(-5, 5, (500, 3))
    factors = rng.normal(size=(n_hinges, 3, 3))
    arguments = points, rng.uniform(-5, 5, (n_hinges, 3)), factors @ factors.mT + 0.01 * np.eye(3)
    expected, result = (gaussian_features(*arguments, 2.0, threads) for threads in (1, 4))
    assert expected.nnz > 0
    for name in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(result, name), getattr(expected, name))


def test_number_of_threads_must_be_positive(config):
    with pytest.raises(ValueError, match="invalid"):
        replace(config, threads=0)


def test_features_are_zero_when_no_point_is_in_reach():
    features = gaussian_features(
        np.zeros((3, 2)), np.full((2, 2), 50.0), np.tile(np.eye(2), (2, 1, 1)), 4
    )
    assert features.shape == (3, 2)
    assert features.nnz == 0


def test_features_accept_empty_inputs():
    assert gaussian_features(np.empty((0, 2)), np.zeros((1, 2)), np.eye(2)[None], 4).shape == (0, 1)
    empty = gaussian_features(np.zeros((3, 2)), np.empty((0, 2)), np.empty((0, 2, 2)), 4)
    assert empty.shape == (3, 0)


def test_sgd_approaches_the_optimum_of_the_objective(config):
    rng = np.random.default_rng(1)
    means, covariances = random_hinges(rng, 8, 2)
    features = gaussian_features(rng.uniform(-3, 3, (400, 2)), means, covariances, 4.0)
    labels = np.where(rng.random(400) < expit(features @ rng.normal(0, 3, 8)), 1, -1)
    l2 = 0.5
    best = minimize(objective, np.zeros(8), (features, labels, l2, 0.0), method="L-BFGS-B").fun
    config = replace(config, lambda_1=l2, lambda_2=0.0, learning_rate=0.02, epochs=100)
    start = objective(np.zeros(8), features, labels, l2, 0.0)
    result = objective(
        train_sgd(features, labels, np.zeros(8), config, rng), features, labels, l2, 0.0
    )
    assert best <= result + 1e-6
    assert result - best < 0.01 * (start - best)


def test_strong_l1_penalty_gives_exactly_zero_weights(config):
    rng = np.random.default_rng(2)
    means, covariances = random_hinges(rng, 5, 2)
    features = gaussian_features(rng.uniform(-3, 3, (100, 2)), means, covariances, 4.0)
    labels = np.where(rng.random(100) < 0.5, 1, -1)
    config = replace(config, lambda_2=1e4)
    np.testing.assert_array_equal(train_sgd(features, labels, np.ones(5), config, rng), 0)


def train_every_hinge_each_step(features, labels, weights, config, rng):
    """SGD as defined, regularizing all hinges after every batch."""
    n = len(labels)
    for epoch in range(config.epochs):
        order = rng.permutation(n)
        if epoch == 0:
            rate = min(config.learning_rate, stable_rate(features[order], config.batch_size))
        for start in range(0, n, config.batch_size):
            chosen = order[start : start + config.batch_size]
            batch, y = features[chosen], labels[chosen]
            step = rate * len(y) / n
            weights = weights + rate * (batch.T @ (y * expit(-y * (batch @ weights))))
            weights = (1 - 2 * config.lambda_1 * step) * weights
            weights = np.sign(weights) * np.maximum(np.abs(weights) - config.lambda_2 * step, 0)
    return weights


@pytest.mark.parametrize("n_points", [40, 640, 650])
@pytest.mark.parametrize(("l2", "l1"), [(0.01, 0.001), (1.0, 0.5), (0.0, 0.5), (12.0, 0.1)])
def test_delayed_regularization_gives_the_same_weights(config, n_points, l2, l1):
    rng = np.random.default_rng(5)
    points = rng.uniform(-10, 10, (n_points, 2))
    labels = np.where(rng.random(n_points) < 0.5, 1, -1)
    # Narrow hinges, some of them out of reach of every point.
    means, covariances = rng.uniform(-15, 15, (400, 2)), np.tile(0.1 * np.eye(2), (400, 1, 1))
    features = gaussian_features(points, means, covariances, 4.0)
    initial = rng.normal(size=400)
    config = replace(config, lambda_1=l2, lambda_2=l1, epochs=3)
    arguments = (features, labels, initial, config)
    expected = train_every_hinge_each_step(*arguments, np.random.default_rng(6))
    result = train_sgd(*arguments, np.random.default_rng(6))
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-12)
    assert np.any(expected != 0)


def test_map_separates_occupied_and_free_space(config):
    rng = np.random.default_rng(3)
    wall = np.stack([np.linspace(-2, 2, 200), rng.normal(3, 0.02, 200)], axis=1)
    free = np.stack([rng.uniform(-2, 2, 2000), rng.uniform(0, 2.8, 2000)], axis=1)
    points, labels = np.concatenate([wall, free]), np.repeat([1, -1], [200, 2000])
    hilbert_map = HilbertMap.from_points(points, labels, config, rng)
    occupied, empty, unknown = hilbert_map.predict(np.array([[0.0, 3.0], [0.0, 1.0], [0.0, 9.0]]))
    assert occupied > 0.8
    assert empty < 0.2
    assert unknown == 0.5


def test_map_generalizes_to_held_out_beams_of_the_synthetic_scene(config):
    frame = SyntheticScene.from_yaml(CONFIGS / "synthetic_2d.yaml").frame(0)
    test_beams = np.arange(len(frame.ranges)) % 5 == 0
    train = frame.labelled_points(~test_beams)
    points, labels = frame.labelled_points(test_beams)
    maps = [HilbertMap.from_points(*train, config, np.random.default_rng(0)) for _ in range(2)]
    assert f_measure(labels, maps[0].predict(points)) > 0.8
    np.testing.assert_array_equal(maps[0].weights, maps[1].weights)


def test_invalid_labels_are_rejected(config):
    with pytest.raises(ValueError, match="labels"):
        HilbertMap.from_points(np.zeros((2, 2)), np.array([0, 1]), config, np.random.default_rng(0))


def test_training_stays_stable_when_many_wide_hinges_overlap(config):
    rng = np.random.default_rng(4)
    points = rng.uniform(-1, 1, (1000, 2))
    labels = np.where(points[:, 0] > 0, 1, -1)
    means, covariances = rng.uniform(-3, 3, (300, 2)), np.tile(4 * np.eye(2), (300, 1, 1))
    features = gaussian_features(points, means, covariances, 4.0)
    assert stable_rate(features, config.batch_size) < 0.1 * config.learning_rate
    weights = train_sgd(features, labels, np.zeros(300), config, rng)
    start = objective(np.zeros(300), features, labels, config.lambda_1, config.lambda_2)
    assert objective(weights, features, labels, config.lambda_1, config.lambda_2) < 0.3 * start

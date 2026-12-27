import numpy as np
import pytest

from dhm.metrics import accuracy, auc, f_measure, negative_log_loss

LABELS = np.array([1, 1, 1, -1, -1])
PROBABILITIES = np.array([0.9, 0.6, 0.2, 0.6, 0.1])


def test_metrics_match_hand_computed_values():
    # Positive-negative pairs: 4 ordered correctly and 1 tie out of 6.
    assert auc(LABELS, PROBABILITIES) == pytest.approx(4.5 / 6)
    assert accuracy(LABELS, PROBABILITIES) == pytest.approx(3 / 5)
    # Precision and recall are both 2/3.
    assert f_measure(LABELS, PROBABILITIES) == pytest.approx(2 / 3)
    expected = -np.log([0.9, 0.6, 0.2, 0.4, 0.9]).mean()
    assert negative_log_loss(LABELS, PROBABILITIES) == pytest.approx(expected)


def test_unknown_space_counts_as_free():
    unknown = np.full(5, 0.5)
    assert auc(LABELS, unknown) == 0.5
    assert accuracy(LABELS, unknown) == pytest.approx(2 / 5)
    assert f_measure(LABELS, unknown) == 0


def test_auc_is_undefined_for_a_single_class():
    assert np.isnan(auc(np.ones(3), np.ones(3)))

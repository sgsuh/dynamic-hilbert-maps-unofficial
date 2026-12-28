import numpy as np

from dhm.association import (
    NO_MATCH,
    NO_OBJECT,
    Association,
    associate_objects,
    compare_places,
    group_objects,
    segment_objects,
)


def line(start, count, spacing=0.2):
    return np.array(start) + np.arange(count)[:, None] * np.array([spacing, 0.0])


def test_chained_clusters_form_one_object_and_small_ones_are_dropped():
    means = np.concatenate([line((0, 0), 10), line((0, 5), 2), line((0, 9), 3)])
    objects = segment_objects(means, 0.25, min_clusters=3)
    assert objects.tolist() == [0] * 10 + [NO_OBJECT] * 2 + [1] * 3


def test_link_distance_is_a_strict_bound():
    means = np.array([[0.0, 0.0], [0.25, 0.0], [0.4, 0.0]])
    assert segment_objects(means, 0.25, 1).tolist() == [0, 1, 1]


def test_segmentation_handles_empty_and_three_dimensional_inputs():
    assert len(segment_objects(np.empty((0, 2)), 1.0, 1)) == 0
    assert segment_objects(np.eye(3), 2.0, 1).tolist() == [0, 0, 0]


def test_each_object_matches_the_target_with_the_closest_cluster():
    source = np.concatenate([line((0, 0), 3), line((0, 5), 3), line((50, 0), 3)])
    # Targets are listed in another order; the second is far from every source.
    target = np.concatenate([line((0.3, 5), 3), line((20, 20), 3), line((0.1, 0.4), 3)])
    objects = np.repeat([0, 1, 2], 3)
    result = associate_objects(source, objects, target, objects, max_distance=1.0)
    assert result.target.tolist() == [2, 0, NO_MATCH]
    np.testing.assert_allclose(result.distance[:2], [np.hypot(0.1, 0.4), 0.1])
    assert result.new_objects(3).tolist() == [1]


def test_discarded_clusters_are_never_matched():
    source, target = line((0, 0), 3), np.concatenate([line((0, 0.1), 1), line((0, 0.8), 3)])
    objects = np.zeros(3, dtype=int)
    result = associate_objects(source, objects, target, np.array([NO_OBJECT, 0, 0, 0]), 1.0)
    assert result.target.tolist() == [0]
    np.testing.assert_allclose(result.distance, [0.8])
    nothing = associate_objects(source, objects, target, np.full(4, NO_OBJECT), 1.0)
    assert nothing.target.tolist() == [NO_MATCH]


def test_groups_contain_all_parts_of_a_split_object():
    # Object 0 splits into targets 0 and 1; sources 1 and 2 merge into target 2;
    # source 3 vanishes, and target 3 is new.
    forward = Association(np.array([0, 2, 2, NO_MATCH]), np.zeros(4))
    backward = Association(np.array([0, 0, 1, NO_MATCH]), np.zeros(4))
    sources, targets = group_objects(forward, backward)
    assert sources[0] == targets[0] == targets[1]
    assert sources[1] == sources[2] == targets[2]
    assert len({sources[0], sources[1], sources[3], targets[3]}) == 4


def test_places_are_occupied_free_or_hidden():
    means = np.array([[0.0, 0], [1, 0], [2, 0], [3, 0]])
    occupied, free = np.array([[0.1, 0], [1.1, 0]]), np.array([[1.0, 0.2], [2, 0.1]])
    # Still occupied; both nearby; free; hidden.
    is_occupied, is_free = compare_places(means, occupied, free, 0.25)
    np.testing.assert_array_equal(is_occupied, [True, True, False, False])
    np.testing.assert_array_equal(is_free, [False, False, True, False])
    is_occupied, is_free = compare_places(means, np.empty((0, 2)), np.empty((0, 2)), 0.25)
    assert not is_occupied.any() and not is_free.any()

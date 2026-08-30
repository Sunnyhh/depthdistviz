import numpy as np
import pytest

from depthdistviz.depth import compute_depth, metric_halfspace_depth


def _reference_metric_halfspace_depth(distances):
    distances = np.asarray(distances, dtype=float)
    observation_count = distances.shape[0]
    probabilities = np.empty((observation_count, observation_count))

    for anchor in range(observation_count):
        for other_anchor in range(observation_count):
            probabilities[anchor, other_anchor] = np.mean(
                distances[:, anchor] <= distances[:, other_anchor]
            )

    depths = np.ones(observation_count)
    for query in range(observation_count):
        for anchor in range(observation_count):
            for other_anchor in range(observation_count):
                if anchor == other_anchor:
                    continue
                if distances[query, anchor] <= distances[query, other_anchor]:
                    depths[query] = min(
                        depths[query], probabilities[anchor, other_anchor]
                    )

    return depths


def _euclidean_distance_matrix(points):
    points = np.asarray(points, dtype=float)
    differences = points[:, None, :] - points[None, :, :]
    return np.linalg.norm(differences, axis=-1)


def test_metric_halfspace_depth_known_line_example():
    distances = _euclidean_distance_matrix([[0], [1], [2]])

    result = metric_halfspace_depth(distances)

    np.testing.assert_allclose(result, [1 / 3, 2 / 3, 1 / 3])


def test_metric_halfspace_depth_matches_ordered_pair_reference_with_ties():
    points = np.array([[1], [-1], [0], [-2], [2], [3]])
    distances = _euclidean_distance_matrix(points)

    result = metric_halfspace_depth(distances)
    expected = _reference_metric_halfspace_depth(distances)

    np.testing.assert_allclose(result, expected)


def test_metric_halfspace_depth_matches_reference_on_small_random_data():
    generator = np.random.default_rng(2026)

    for observation_count in range(2, 8):
        for dimension in (1, 2, 4):
            points = generator.integers(-3, 4, size=(observation_count, dimension))
            distances = _euclidean_distance_matrix(points)

            np.testing.assert_allclose(
                metric_halfspace_depth(distances),
                _reference_metric_halfspace_depth(distances),
            )


def test_metric_halfspace_depth_does_not_change_input():
    distances = _euclidean_distance_matrix([[0, 0], [1, 0], [0, 1]])
    original = distances.copy()

    metric_halfspace_depth(distances)

    np.testing.assert_array_equal(distances, original)


@pytest.mark.parametrize(
    "distances",
    [
        np.ones((2, 3)),
        np.array([[0.0, 1.0], [2.0, 0.0]]),
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        np.array([[0.0, -1.0], [-1.0, 0.0]]),
        np.array([[0.0, np.nan], [np.nan, 0.0]]),
        np.zeros((1, 1)),
    ],
)
def test_metric_halfspace_depth_rejects_invalid_distance_matrices(distances):
    with pytest.raises(ValueError):
        metric_halfspace_depth(distances)


def test_compute_depth_uses_metric_halfspace_depth_by_default():
    distances = _euclidean_distance_matrix([[0], [1], [2]])

    np.testing.assert_allclose(
        compute_depth(distances), metric_halfspace_depth(distances)
    )


def test_compute_depth_accepts_custom_metrics_and_keyword_arguments():
    observations = [10, 20, 30]

    def custom_depth(data, scale):
        return scale * np.arange(1, len(data) + 1, dtype=float)

    result = compute_depth(observations, metric=custom_depth, scale=0.25)

    np.testing.assert_allclose(result, [0.25, 0.5, 0.75])


@pytest.mark.parametrize(
    "metric",
    [
        lambda _data: 1.0,
        lambda _data: np.ones((3, 1)),
        lambda _data: np.ones(2),
        lambda _data: np.array([0.5, np.nan, 0.5]),
        lambda _data: np.array([0.5, -0.1, 0.5]),
    ],
)
def test_compute_depth_rejects_invalid_metric_results(metric):
    with pytest.raises((TypeError, ValueError)):
        compute_depth([1, 2, 3], metric=metric)


def test_compute_depth_rejects_invalid_data_or_metric():
    with pytest.raises(TypeError):
        compute_depth([1, 2, 3], metric="not callable")
    with pytest.raises(ValueError):
        compute_depth([], metric=lambda data: np.ones(len(data)))
    with pytest.raises(TypeError):
        compute_depth(1, metric=lambda _data: np.ones(1))

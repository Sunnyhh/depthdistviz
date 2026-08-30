from functools import partial

import networkx as nx
import numpy as np
import pytest

from depthdistviz.distances import (
    euclidean_distance,
    full_procrustes_distance,
    lp_distance,
    pairwise_distance_matrix,
    spherical_geodesic_distance,
    validate_distance_matrix,
)


def test_euclidean_distance_uses_all_numeric_entries():
    first = np.array([[0.0, 1.0], [2.0, 3.0]])
    second = np.array([[0.0, 1.0], [2.0, 7.0]])

    assert euclidean_distance(first, second) == pytest.approx(4.0)


@pytest.mark.parametrize(
    ("p", "expected"),
    [(1, 7.0), (2, 5.0), (np.inf, 4.0)],
)
def test_lp_distance_known_values(p, expected):
    first = np.array([0.0, 0.0])
    second = np.array([3.0, 4.0])

    assert lp_distance(first, second, p=p) == pytest.approx(expected)


def test_numeric_distances_reject_invalid_inputs():
    with pytest.raises(ValueError):
        euclidean_distance([0, 1], [0, 1, 2])
    with pytest.raises(ValueError):
        euclidean_distance([0, np.nan], [0, 1])
    with pytest.raises(ValueError):
        lp_distance([0, 1], [1, 2], p=0.5)
    with pytest.raises(TypeError):
        lp_distance([0, 1], [1, 2], p=True)


def test_full_procrustes_ignores_translation_scale_and_rotation():
    shape = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 3.0]])
    rotation = np.array([[0.0, -1.0], [1.0, 0.0]])
    transformed = 3.0 * (shape @ rotation.T) + np.array([5.0, -2.0])

    assert full_procrustes_distance(shape, transformed) == pytest.approx(
        0.0, abs=1e-12
    )

    reflected = shape * np.array([-1.0, 1.0])
    assert full_procrustes_distance(shape, reflected) > 1e-6


def test_full_procrustes_rejects_invalid_shapes():
    with pytest.raises(ValueError):
        full_procrustes_distance(np.zeros((3, 2)), np.ones((4, 2)))
    with pytest.raises(ValueError):
        full_procrustes_distance(np.zeros((3, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError):
        full_procrustes_distance(np.ones(3), np.ones(3))


def test_spherical_geodesic_distance_known_values():
    first = np.array([1.0, 0.0, 0.0])
    orthogonal = np.array([0.0, 2.0, 0.0])
    antipodal = np.array([-1.0, 0.0, 0.0])

    assert spherical_geodesic_distance(first, orthogonal) == pytest.approx(np.pi / 2)
    assert spherical_geodesic_distance(first, antipodal, radius=2.0) == pytest.approx(
        2.0 * np.pi
    )


def test_spherical_geodesic_distance_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        spherical_geodesic_distance([0, 0, 0], [1, 0, 0])
    with pytest.raises(ValueError):
        spherical_geodesic_distance([1, 0], [0, 1], radius=0)
    with pytest.raises(ValueError):
        spherical_geodesic_distance([1], [1])


def test_pairwise_distance_matrix_for_one_or_two_collections():
    first = np.array([[0.0, 0.0], [3.0, 4.0]])
    second = np.array([[0.0, 4.0], [6.0, 8.0]])

    within = pairwise_distance_matrix(first)
    across = pairwise_distance_matrix(first, second)

    np.testing.assert_allclose(within, [[0.0, 5.0], [5.0, 0.0]])
    np.testing.assert_allclose(across, [[4.0, 10.0], [3.0, 5.0]])


def test_pairwise_distance_matrix_accepts_callable_metrics():
    observations = np.array([[0.0, 0.0], [3.0, 4.0]])
    manhattan = partial(lp_distance, p=1)

    result = pairwise_distance_matrix(observations, metric=manhattan)

    np.testing.assert_allclose(result, [[0.0, 7.0], [7.0, 0.0]])


def test_pairwise_distance_matrix_accepts_networkx_graph_edit_distance():
    graphs = [nx.path_graph(3), nx.path_graph(4)]

    result = pairwise_distance_matrix(graphs, metric=nx.graph_edit_distance)

    np.testing.assert_allclose(result, [[0.0, 2.0], [2.0, 0.0]])


@pytest.mark.parametrize(
    "metric",
    [
        lambda _first, _second: -1.0,
        lambda _first, _second: np.nan,
        lambda _first, _second: np.array([0.0, 1.0]),
    ],
)
def test_pairwise_distance_matrix_rejects_invalid_metric_results(metric):
    with pytest.raises((TypeError, ValueError)):
        pairwise_distance_matrix([0, 1], metric=metric)


def test_validate_distance_matrix_accepts_rectangular_matrices():
    matrix = np.array([[0.0, -5e-13], [2.0, 3.0], [4.0, 5.0]])

    result = validate_distance_matrix(matrix, expected_shape=(3, 2))

    assert result.shape == (3, 2)
    assert result[0, 1] == 0.0
    assert not np.shares_memory(result, matrix)


def test_validate_distance_matrix_checks_requested_properties():
    with pytest.raises(ValueError):
        validate_distance_matrix(np.ones((2, 3)), require_square=True)
    with pytest.raises(ValueError):
        validate_distance_matrix([[0, 1], [2, 0]], require_symmetric=True)
    with pytest.raises(ValueError):
        validate_distance_matrix([[1, 0], [0, 1]], require_zero_diagonal=True)
    with pytest.raises(ValueError):
        validate_distance_matrix([[0, -1], [1, 0]])
    with pytest.raises(ValueError):
        validate_distance_matrix([[0, np.inf], [1, 0]])


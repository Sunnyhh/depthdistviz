"""
Distance functions and matrix helpers for object-valued data.

A distance metric is any callable with the signature
``metric(x, y) -> nonnegative float``. Custom metrics can be used without
changing the pairwise matrix code.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any, TypeAlias

import numpy as np
from geomstats.geometry.hypersphere import Hypersphere
from scipy.spatial import distance as scipy_distance


DistanceMetric: TypeAlias = Callable[[Any, Any], float]

__all__ = [
    "DistanceMetric",
    "euclidean_distance",
    "lp_distance",
    "full_procrustes_distance",
    "spherical_geodesic_distance",
    "pairwise_distance_matrix",
    "validate_distance_matrix",
]


def _numeric_arrays(x, y, *, name):
    """Return two finite floating-point arrays with matching shapes."""
    try:
        x_array = np.asarray(x, dtype=float)
        y_array = np.asarray(y, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} expects numeric array-like objects.") from exc

    if x_array.shape != y_array.shape:
        raise ValueError(
            f"{name} expects matching shapes; got "
            f"{x_array.shape} and {y_array.shape}."
        )
    if x_array.size == 0:
        raise ValueError(f"{name} does not accept empty objects.")
    if not np.all(np.isfinite(x_array)) or not np.all(np.isfinite(y_array)):
        raise ValueError(f"{name} expects only finite values.")

    return x_array, y_array


def _numeric_object_matrix(objects, *, name):
    """Return numeric objects as rows in a finite matrix."""
    try:
        matrix = np.asarray(objects, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must contain equally shaped numeric objects.") from exc

    matrix = matrix.reshape(len(objects), -1)
    if matrix.shape[1] == 0:
        raise ValueError(f"{name} must not contain empty objects.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values.")

    return matrix


@cache
def _unit_hypersphere(ambient_dimension):
    """Return a cached unit hypersphere."""
    return Hypersphere(dim=ambient_dimension - 1)


# Euclidean distance
def euclidean_distance(x, y):
    """Return the Euclidean distance between equally shaped numeric objects."""
    x_array, y_array = _numeric_arrays(x, y, name="euclidean_distance")
    return float(
        scipy_distance.euclidean(x_array.reshape(-1), y_array.reshape(-1))
    )


# Lp distance
def lp_distance(x, y, *, p=2.0):
    """Return the discrete L-p distance between numeric objects.

    Parameters
    ----------
    x, y:
        Numeric objects with matching shapes.  Multi-dimensional objects are
        flattened before their elementwise differences are aggregated.
    p:
        A real value greater than or equal to one, or ``numpy.inf``.
    """
    if isinstance(p, bool):
        raise TypeError("p must be a real number greater than or equal to one.")

    try:
        p = float(p)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "p must be a real number greater than or equal to one."
        ) from exc

    if np.isnan(p) or p < 1.0:
        raise ValueError("p must be greater than or equal to one.")

    x_array, y_array = _numeric_arrays(x, y, name="lp_distance")
    return float(
        scipy_distance.minkowski(
            x_array.reshape(-1),
            y_array.reshape(-1),
            p=p,
        )
    )


# Full procrustes distance
def full_procrustes_distance(shape_x, shape_y):
    """Return the full Procrustes distance between two planar landmark shapes.

    Translation, centroid size, and orientation-preserving planar rotation are
    removed.  Reflections are not identified.  Each shape must have dimensions
    ``(n_landmarks, 2)``, with corresponding landmarks in the same row order.
    """
    shape_x, shape_y = _numeric_arrays(
        shape_x,
        shape_y,
        name="full_procrustes_distance",
    )
    if shape_x.ndim != 2 or shape_x.shape[1] != 2:
        raise ValueError(
            "full_procrustes_distance expects shapes with dimensions "
            "(n_landmarks, 2)."
        )
    if shape_x.shape[0] < 2:
        raise ValueError("At least two landmarks are required.")

    centered_x = shape_x - shape_x.mean(axis=0, keepdims=True)
    centered_y = shape_y - shape_y.mean(axis=0, keepdims=True)
    size_x = np.linalg.norm(centered_x)
    size_y = np.linalg.norm(centered_y)

    if size_x == 0.0 or size_y == 0.0:
        raise ValueError("Landmark shapes must have nonzero centroid size.")

    preshape_x = centered_x / size_x
    preshape_y = centered_y / size_y
    complex_x = preshape_x[:, 0] + 1j * preshape_x[:, 1]
    complex_y = preshape_y[:, 0] + 1j * preshape_y[:, 1]

    similarity = np.clip(np.abs(np.vdot(complex_x, complex_y)), 0.0, 1.0)
    squared_distance = max(0.0, 1.0 - similarity**2)
    if squared_distance <= 10.0 * np.finfo(float).eps:
        squared_distance = 0.0

    return float(np.sqrt(squared_distance))


# Geodesic distance
def spherical_geodesic_distance(x, y, *, radius=1.0):
    """Return the great-circle distance between two nonzero vectors.

    Inputs are normalized. ``radius=1`` returns radians.
    """
    x_array, y_array = _numeric_arrays(
        x,
        y,
        name="spherical_geodesic_distance",
    )
    if x_array.ndim != 1:
        raise ValueError(
            "spherical_geodesic_distance expects one-dimensional vectors."
        )
    if x_array.size < 2:
        raise ValueError(
            "spherical_geodesic_distance expects at least two coordinates."
        )

    try:
        radius = float(radius)
    except (TypeError, ValueError) as exc:
        raise TypeError("radius must be a positive finite number.") from exc

    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("radius must be a positive finite number.")

    x_norm = np.linalg.norm(x_array)
    y_norm = np.linalg.norm(y_array)
    if x_norm == 0.0 or y_norm == 0.0:
        raise ValueError("Spherical points must be nonzero vectors.")

    sphere = _unit_hypersphere(x_array.size)
    angle = sphere.metric.dist(x_array, y_array)
    return float(radius * angle)


# Validates the output of a distance metric
def _distance_value(metric, x, y, *, row, column):
    """Evaluate and validate one scalar distance value."""
    try:
        raw_value = metric(x, y)
    except Exception as exc:
        raise ValueError(
            f"The metric failed for objects at row {row} and column {column}."
        ) from exc

    value_array = np.asarray(raw_value)
    if value_array.ndim != 0 or np.iscomplexobj(value_array):
        raise TypeError(
            "A distance metric must return one real scalar; "
            f"row {row}, column {column} returned {raw_value!r}."
        )

    try:
        value = float(value_array)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "A distance metric must return one real scalar; "
            f"row {row}, column {column} returned {raw_value!r}."
        ) from exc

    if not np.isfinite(value):
        raise ValueError(
            "Distance values must be finite; "
            f"row {row}, column {column} returned {value}."
        )
    if value < 0.0:
        raise ValueError(
            "Distance values must be nonnegative; "
            f"row {row}, column {column} returned {value}."
        )

    return value


def pairwise_distance_matrix(objects, other_objects=None, *, metric=None):
    """Calculate within-set or cross-set distances using a scalar metric.

    Parameters
    ----------
    objects:
        A nonempty iterable of arbitrary objects.
    other_objects:
        An optional second nonempty iterable.  If omitted, the metric is
        assumed to be symmetric and only the upper triangle is evaluated.
    metric:
        A callable with signature ``metric(x, y) -> nonnegative float``.
        Numeric objects use :func:`euclidean_distance` by default.

    Returns
    -------
    numpy.ndarray
        A square matrix with shape ``(n_objects, n_objects)`` when
        ``other_objects`` is omitted, otherwise a rectangular matrix with
        shape ``(n_objects, n_other_objects)``.

    Notes
    -----
    Pass a custom callable for other metrics. Precomputed matrices can be
    checked with :func:`validate_distance_matrix`. For graphs, pass
    ``networkx.graph_edit_distance`` directly.
    """
    use_scipy = metric is None
    if not use_scipy and not callable(metric):
        raise TypeError("metric must be callable.")

    try:
        objects = list(objects)
    except TypeError as exc:
        raise TypeError("objects must be an iterable of objects.") from exc
    if not objects:
        raise ValueError("objects must contain at least one object.")

    if other_objects is None:
        if use_scipy:
            numeric_objects = _numeric_object_matrix(objects, name="objects")
            condensed = scipy_distance.pdist(numeric_objects, metric="euclidean")
            return scipy_distance.squareform(condensed)

        n_objects = len(objects)
        distances = np.empty((n_objects, n_objects), dtype=float)

        for row in range(n_objects):
            for column in range(row, n_objects):
                value = _distance_value(
                    metric,
                    objects[row],
                    objects[column],
                    row=row,
                    column=column,
                )
                distances[row, column] = value
                distances[column, row] = value

        return distances

    try:
        other_objects = list(other_objects)
    except TypeError as exc:
        raise TypeError("other_objects must be an iterable of objects.") from exc
    if not other_objects:
        raise ValueError("other_objects must contain at least one object.")

    if use_scipy:
        numeric_objects = _numeric_object_matrix(objects, name="objects")
        numeric_other_objects = _numeric_object_matrix(
            other_objects,
            name="other_objects",
        )
        if numeric_objects.shape[1] != numeric_other_objects.shape[1]:
            raise ValueError(
                "objects and other_objects must contain equally shaped objects."
            )
        return scipy_distance.cdist(
            numeric_objects,
            numeric_other_objects,
            metric="euclidean",
        )

    distances = np.empty((len(objects), len(other_objects)), dtype=float)
    for row, obj in enumerate(objects):
        for column, other_obj in enumerate(other_objects):
            distances[row, column] = _distance_value(
                metric,
                obj,
                other_obj,
                row=row,
                column=column,
            )

    return distances


def validate_distance_matrix(
    distances,
    *,
    name="distances",
    expected_shape=None,
    require_square=False,
    require_symmetric=False,
    require_zero_diagonal=False,
    atol=1e-12,
):
    """Validate a precomputed distance matrix and return a floating copy.

    Rectangular matrices are valid by default. Square-matrix checks are
    optional.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a nonempty string.")
    if isinstance(atol, bool):
        raise TypeError("atol must be a nonnegative finite number.")

    try:
        atol = float(atol)
    except (TypeError, ValueError) as exc:
        raise TypeError("atol must be a nonnegative finite number.") from exc
    if not np.isfinite(atol) or atol < 0.0:
        raise ValueError("atol must be a nonnegative finite number.")

    try:
        matrix = np.array(distances, dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a numeric two-dimensional array.") from exc

    if matrix.ndim != 2:
        raise ValueError(
            f"{name} must be two-dimensional; got {matrix.ndim} dimensions."
        )
    if 0 in matrix.shape:
        raise ValueError(f"{name} must have at least one row and one column.")
    if expected_shape is not None and matrix.shape != tuple(expected_shape):
        raise ValueError(
            f"{name} must have shape {tuple(expected_shape)}; got {matrix.shape}."
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values.")
    if np.any(matrix < -atol):
        minimum = float(np.min(matrix))
        raise ValueError(
            f"{name} must contain nonnegative distances; minimum is {minimum}."
        )

    matrix[matrix < 0.0] = 0.0

    needs_square = require_square or require_symmetric or require_zero_diagonal
    if needs_square and matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be square; got shape {matrix.shape}.")
    if require_symmetric and not np.allclose(
        matrix,
        matrix.T,
        rtol=0.0,
        atol=atol,
    ):
        raise ValueError(f"{name} must be symmetric within atol={atol}.")
    if require_zero_diagonal and not np.allclose(
        np.diag(matrix),
        0.0,
        rtol=0.0,
        atol=atol,
    ):
        raise ValueError(f"{name} must have a zero diagonal within atol={atol}.")

    return matrix

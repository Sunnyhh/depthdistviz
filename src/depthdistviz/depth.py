"""Depth functions for object-valued data."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeAlias

import numpy as np

from .distances import validate_distance_matrix


DepthMetric: TypeAlias = Callable[..., Any]

__all__ = [
    "DepthMetric",
    "metric_halfspace_depth",
    "compute_depth",
]


def metric_halfspace_depth(distances, *, atol=1e-12):
    """Return in-sample metric halfspace depths.

    Each observation is used as a data point, anchor, and query. The input must
    be a square within-sample distance matrix.

    Parameters
    ----------
    distances:
        Pairwise distances between observations.
    atol:
        Tolerance used to validate symmetry and the diagonal.

    Returns
    -------
    numpy.ndarray
        One depth value per observation.
    """
    matrix = validate_distance_matrix(
        distances,
        name="distances",
        require_square=True,
        require_symmetric=True,
        require_zero_diagonal=True,
        atol=atol,
    )
    n_observations = matrix.shape[0]
    if n_observations < 2:
        raise ValueError(
            "metric_halfspace_depth requires at least two observations."
        )

    matrix = (matrix + matrix.T) / 2.0
    np.fill_diagonal(matrix, 0.0)

    probabilities = np.empty(
        (n_observations, n_observations),
        dtype=float,
    )
    for first_anchor in range(n_observations):
        first_distances = matrix[:, first_anchor, np.newaxis]
        probabilities[first_anchor] = np.mean(
            first_distances <= matrix,
            axis=0,
        )

    distinct_anchors = ~np.eye(n_observations, dtype=bool)
    depths = np.empty(n_observations, dtype=float)

    for query, query_distances in enumerate(matrix):
        contains_query = (
            query_distances[:, np.newaxis]
            <= query_distances[np.newaxis, :]
        )
        depths[query] = np.min(
            probabilities[contains_query & distinct_anchors]
        )

    return depths


def compute_depth(data, *, metric=metric_halfspace_depth, **metric_kwargs):
    """Calculate and validate depths using a callable metric."""
    if not callable(metric):
        raise TypeError("metric must be callable.")

    try:
        expected_length = len(data)
    except TypeError as exc:
        raise TypeError("data must be a sized collection.") from exc
    if expected_length == 0:
        raise ValueError("data must contain at least one observation.")

    raw_depths = metric(data, **metric_kwargs)
    try:
        depths = np.array(raw_depths, dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise TypeError("A depth metric must return numeric values.") from exc

    if depths.ndim != 1:
        raise ValueError("A depth metric must return a one-dimensional array.")
    if depths.size != expected_length:
        raise ValueError(
            "A depth metric must return one value per observation; "
            f"expected {expected_length}, got {depths.size}."
        )
    if not np.all(np.isfinite(depths)):
        raise ValueError("Depth values must be finite.")
    if np.any(depths < 0.0):
        raise ValueError("Depth values must be nonnegative.")

    return depths

from __future__ import annotations

import numpy as np

def validate_depth(depth, n_objects=None):
    depth = np.asarray(depth, dtype=float).reshape(-1)

    if depth.size == 0:
        raise ValueError("depth must contain at least one value.")
    if not np.all(np.isfinite(depth)):
        raise ValueError("depth must contain only finite values.")
    if n_objects is not None and depth.size != n_objects:
        raise ValueError(
            f"depth has length {depth.size}, but objects has length {n_objects}."
        )

    return depth


def depth_radii(depth, radius_scale=0.35, decimals=4):
    rounded = np.round(depth, decimals)
    levels, counts = np.unique(rounded, return_counts=True)

    minimum = levels[0]
    maximum = levels[-1]
    minimum_radius = radius_scale * 0.10

    if minimum == maximum:
        radii = {level: radius_scale for level in levels}

    elif counts[-1] == 1:
        second_highest = levels[-2]
        denominator = max(second_highest - minimum, 1e-12)

        radii = {
            level: (
                0.0
                if level == maximum
                else minimum_radius
                + (radius_scale - minimum_radius)
                * (second_highest - level)
                / denominator
            )
            for level in levels
        }

    else:
        radii = {
            level: minimum_radius
            + (radius_scale - minimum_radius)
            * (maximum - level)
            / (maximum - minimum)
            for level in levels
        }

    return rounded, levels, radii


def radial_positions(depth, radius_scale=0.35, rng_seed=0):
    rounded, levels, radii = depth_radii(depth, radius_scale)
    rng = np.random.default_rng(rng_seed)
    positions = np.empty((len(depth), 2), dtype=float)

    for level in levels:
        indices = np.flatnonzero(rounded == level)
        angles = rng.uniform(0, 2 * np.pi, size=len(indices))
        radius = radii[level]

        positions[indices, 0] = radius * np.cos(angles)
        positions[indices, 1] = radius * np.sin(angles)

    return positions, levels, radii


def representative_indices(depth):
    """Return two shallow, two middle and two deep observations."""
    if len(depth) < 6:
        raise ValueError("At least six objects are required.")

    order = np.argsort(depth)
    middle = len(order) // 2

    return np.array([
        order[0],
        order[1],
        order[middle - 1],
        order[middle],
        order[-2],
        order[-1],
    ])
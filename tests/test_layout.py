import numpy as np
import pytest

from depthdistviz.layout import radial_positions


@pytest.mark.parametrize(
    "depth, expected_radii",
    [
        ([0.01, 0.43, 0.43, 0.44, 0.45],
         [0.35, 0.35 * 2 / 44, 0.35 * 2 / 44, 0.35 / 44, 0.0]),
        ([0.1, 0.1, 0.5], [0.35, 0.35, 0.0]),
        ([0.1, 0.3, 0.5, 0.5], [0.35, 0.1925, 0.035, 0.035]),
        ([0.5, 0.5], [0.35, 0.35]),
        ([0.5], [0.35]),
        ([0.1, 0.49999, 0.5], [0.35, 0.035, 0.035]),
    ],
)
def test_radial_positions_preserve_depth_scale_and_ties(depth, expected_radii):
    positions, _, _ = radial_positions(np.array(depth), rng_seed=42)
    np.testing.assert_allclose(np.linalg.norm(positions, axis=1), expected_radii)

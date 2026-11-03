import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.text import Text
import numpy as np

from .layout import (
    radial_positions,
    representative_indices,
    validate_depth,
)
from .renderers import (
    depth_colors,
    get_distribution_renderer,
    get_object_renderer,
)


def depth_based_distribution_plot(
    depth,
    objects=None,
    object_type=None,
    *,
    distribution_renderer=None,
    object_renderer=None,
    cmap="Blues",
    radius_scale=0.35,
    rng_seed=0,
    figsize=(16, 9),
    fontsize=14,
):
    """Plot depth and object views with a common text size in points.

    ``fontsize`` controls titles, axis labels, major and minor tick labels,
    colorbar text, legends, and annotations across all panels, including
    custom renderers. It must be a positive finite number (default: 14).
    Matplotlib's global font settings are not changed.
    """
    fontsize = float(fontsize)
    if not np.isfinite(fontsize) or fontsize <= 0:
        raise ValueError("fontsize must be a positive finite number.")

    n_objects = None if objects is None else len(objects)
    depth = validate_depth(depth, n_objects)

    colors = depth_colors(depth, cmap=cmap)
    radial_xy, levels, radii = radial_positions(
        depth,
        radius_scale=radius_scale,
        rng_seed=rng_seed,
    )

    fig = plt.figure(figsize=figsize, constrained_layout=True)
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=(2.0, 1.6),
        width_ratios=(1.0, 1.0, 0.04),
    )

    ax_histogram = fig.add_subplot(grid[0, 0])
    ax_radial = fig.add_subplot(grid[0, 1])
    ax_colorbar = fig.add_subplot(grid[0, 2])

    _draw_depth_histogram(ax_histogram, depth, colors)
    _draw_radial_plot(
        ax_radial,
        radial_xy,
        levels,
        radii,
        depth,
        colors,
    )
    _draw_colorbar(fig, ax_colorbar, depth, cmap)

    axes = {
        "histogram": ax_histogram,
        "radial": ax_radial,
        "colorbar": ax_colorbar,
    }

    if objects is not None:
        axes.update(
            _draw_objects(
                fig,
                grid,
                objects,
                depth,
                colors,
                object_type,
                distribution_renderer,
                object_renderer,
            )
        )

    _set_figure_fontsize(fig, fontsize)
    return fig, axes


def _set_figure_fontsize(fig, fontsize):
    """Apply font sizing after all built-in and custom panels are rendered."""
    for ax in fig.axes:
        # Also sets defaults for tick labels created on a later draw or zoom.
        ax.tick_params(axis="both", which="both", labelsize=fontsize)
    for text in fig.findobj(match=Text):
        text.set_fontsize(fontsize)


def _shifted_colormap(cmap="Blues", shift=0.25):
    """Return a colormap matching the shifted colors used by the renderers."""
    cmap_object = plt.colormaps[cmap]
    samples = np.linspace(0.0, 1.0, 256)
    return ListedColormap(
        cmap_object(np.clip(samples + shift, 0.0, 1.0)),
        name=f"{cmap}_shifted",
    )


def _depth_normalization(depth):
    """Create a stable normalization, including for constant depth values."""
    minimum = float(np.min(depth))
    maximum = float(np.max(depth))

    if minimum == maximum:
        padding = 0.5 if minimum == 0 else abs(minimum) * 0.05
        return Normalize(vmin=minimum - padding, vmax=maximum + padding)

    return Normalize(vmin=minimum, vmax=maximum)


def _draw_depth_histogram(ax, depth, colors, decimals=4):
    """Draw a stacked dot histogram and return each observation's position."""
    rounded = np.round(depth, decimals)
    positions = np.empty((len(depth), 2), dtype=float)

    for level in np.unique(rounded):
        indices = np.flatnonzero(rounded == level)
        heights = np.arange(1, len(indices) + 1)
        positions[indices, 0] = depth[indices]
        positions[indices, 1] = heights
        ax.scatter(
            depth[indices],
            heights,
            c=colors[indices],
            s=55,
            edgecolors="white",
            linewidths=0.4,
        )

    ax.set_xlabel("Depth")
    ax.set_ylabel("Count")
    ax.set_title("Depth Distribution")
    ax.set_ylim(bottom=0)
    ax.grid(axis="x", alpha=0.2)

    return positions


def _draw_radial_plot(ax, radial_xy, levels, radii, depth, colors):
    """Draw observations on depth rings, with deeper points near the centre."""
    ax.scatter(
        radial_xy[:, 0],
        radial_xy[:, 1],
        c=colors,
        s=28,
        edgecolors="white",
        linewidths=0.35,
        zorder=2,
    )

    theta = np.linspace(0.0, 2.0 * np.pi, 360)
    for level in levels:
        radius = radii[level]
        if radius > 0:
            ax.plot(
                radius * np.cos(theta),
                radius * np.sin(theta),
                color="black",
                linewidth=0.5,
                alpha=0.2,
                zorder=1,
            )

    limit = max(radii.values(), default=1.0)
    margin = max(limit * 0.08, 0.01)
    ax.set_xlim(-limit - margin, limit + margin)
    ax.set_ylim(-limit - margin, limit + margin)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Spread")
    ax.set_ylabel("Spread")
    ax.set_title("Radial Depth Plot")


def _draw_colorbar(fig, ax, depth, cmap):
    """Draw a colorbar that uses the same shifted palette as the objects."""
    scalar_mappable = plt.cm.ScalarMappable(
        norm=_depth_normalization(depth),
        cmap=_shifted_colormap(cmap),
    )
    scalar_mappable.set_array([])
    colorbar = fig.colorbar(scalar_mappable, cax=ax)
    colorbar.set_label("Depth")
    return colorbar


def _draw_objects(
    fig,
    grid,
    objects,
    depth,
    colors,
    object_type,
    distribution_renderer,
    object_renderer,
):
    """Draw either the full distribution or six representative objects."""
    if distribution_renderer is not None and not callable(distribution_renderer):
        raise TypeError("distribution_renderer must be callable.")
    if object_renderer is not None and not callable(object_renderer):
        raise TypeError("object_renderer must be callable.")

    # An explicitly supplied object renderer requests a representative gallery.
    if distribution_renderer is None and object_renderer is None:
        distribution_renderer = get_distribution_renderer(object_type)

    if distribution_renderer is not None:
        projection = (
            "3d"
            if isinstance(object_type, str)
            and object_type.lower() in {"euclidean_3d", "r3", "sphere_3d", "sphere"}
            else None
        )
        ax = fig.add_subplot(grid[1, :2], projection=projection)
        distribution_renderer(ax, objects, depth=depth, colors=colors)
        return {"distribution": ax}

    if object_renderer is None:
        object_renderer = get_object_renderer(object_type)
    if object_renderer is None:
        raise ValueError(
            f"No renderer is available for object_type={object_type!r}. "
            "Provide distribution_renderer or object_renderer."
        )

    indices = representative_indices(depth)
    gallery_grid = grid[1, :].subgridspec(1, len(indices), wspace=0.2)
    gallery_axes = []
    labels = (
        "Lowest",
        "2nd lowest",
        "Middle 1",
        "Middle 2",
        "2nd highest",
        "Highest",
    )

    is_3d = (
        isinstance(object_type, str)
        and object_type.lower() in {"landmark_shape_3d", "shape_3d"}
    )

    for column, (index, label) in enumerate(zip(indices, labels)):
        ax = fig.add_subplot(
            gallery_grid[0, column],
            projection="3d" if is_3d else None,
        )
        object_renderer(ax, objects[index])
        ax.set_title(f"{label}\nIndex {index} | {depth[index]:.4f}", fontsize=8)
        gallery_axes.append(ax)

    return {
        "representatives": gallery_axes,
        "representative_indices": indices,
    }

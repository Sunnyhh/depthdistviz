"""Renderers for depth-based distribution visualization."""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


Renderer = Callable[..., None]


def depth_colors(depth, cmap="Blues", shift=0.25):
    depth = np.asarray(depth, dtype=float).reshape(-1)
    cmap_obj = plt.colormaps[cmap]
    norm = plt.Normalize(vmin=float(np.min(depth)), vmax=float(np.max(depth)))

    return cmap_obj(np.clip(norm(depth) + shift, 0.0, 1.0))


#######################################################################
# Full distribution renderers


def render_euclidean_2d_distribution(ax, objects, depth=None, colors=None):
    arr = np.asarray(objects, dtype=float)

    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("euclidean_2d objects must have shape (n_objects, 2).")

    if colors is None:
        colors = depth_colors(depth) if depth is not None else "C0"

    ax.scatter(arr[:, 0], arr[:, 1], c=colors, s=25, edgecolors="black", linewidths=0.4)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("2D Euclidean Distribution")


def render_euclidean_3d_distribution(ax, objects, depth=None, colors=None):
    arr = np.asarray(objects, dtype=float)

    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("euclidean_3d objects must have shape (n_objects, 3).")

    if colors is None:
        colors = depth_colors(depth) if depth is not None else "C0"

    ax.scatter(arr[:, 0], arr[:, 1], arr[:, 2], c=colors, s=25, edgecolors="black", linewidths=0.3)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_zlabel("x3")
    ax.set_title("3D Euclidean Distribution")


def render_function_1d_distribution(ax, objects, depth=None, colors=None, x=None):
    curves = np.asarray(objects, dtype=float)

    if curves.ndim != 2:
        raise ValueError("function_1d objects must have shape (n_functions, n_grid).")

    if x is None:
        x = np.arange(curves.shape[1])

    if colors is None:
        colors = depth_colors(depth) if depth is not None else ["C0"] * len(curves)

    for curve, color in zip(curves, colors):
        ax.plot(x, curve, color=color, alpha=0.85, linewidth=1.0)

    ax.set_xlabel("t")
    ax.set_ylabel("f(t)")
    ax.set_title("Functional Distribution")


def render_function_2d_distribution(ax, objects, depth=None, colors=None):
    curves = np.asarray(objects, dtype=float)

    if curves.ndim != 3 or curves.shape[2] != 2:
        raise ValueError("function_2d objects must have shape (n_functions, n_grid, 2).")

    if colors is None:
        colors = depth_colors(depth) if depth is not None else ["C0"] * len(curves)

    for curve, color in zip(curves, colors):
        ax.plot(curve[:, 0], curve[:, 1], color=color, alpha=0.85, linewidth=1.0)

    ax.set_xlabel("x(t)")
    ax.set_ylabel("y(t)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("2D Functional Distribution")


def render_sphere_3d_distribution(ax, objects, depth=None, colors=None):
    pts = np.asarray(objects, dtype=float)

    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("sphere_3d objects must have shape (n_objects, 3).")

    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 25)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))

    ax.plot_wireframe(xs, ys, zs, color="gray", alpha=0.12, linewidth=0.5)

    if colors is None:
        colors = depth_colors(depth) if depth is not None else "C0"

    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=colors, s=28, edgecolors="black", linewidths=0.3)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_title("Sphere-Valued Distribution")


#######################################################################
# Representative object renderers


def render_graph_object(ax, obj, positions=None, seed=0):
    if not isinstance(obj, nx.Graph):
        raise TypeError("graph object renderer expects a networkx.Graph.")

    if positions is None:
        positions = nx.spring_layout(obj, seed=seed)

    nx.draw(obj, positions, ax=ax, node_size=40, width=0.7, with_labels=False)
    ax.axis("off")


def render_landmark_shape_2d_object(ax, obj, invert_yaxis=True, close_shape=False):
    shape = np.asarray(obj, dtype=float)

    if shape.ndim != 2 or shape.shape[1] != 2:
        raise ValueError("landmark_shape_2d object must have shape (n_landmarks, 2).")

    ax.plot(shape[:, 0], shape[:, 1], "-o", markersize=3, linewidth=1.0, color="C0")

    if close_shape:
        ax.plot([shape[-1, 0], shape[0, 0]], [shape[-1, 1], shape[0, 1]], color="C0", linewidth=1.0)

    ax.set_aspect("equal", adjustable="box")

    if invert_yaxis:
        ax.invert_yaxis()

    ax.axis("off")


def render_landmark_shape_3d_object(ax, obj):
    shape = np.asarray(obj, dtype=float)

    if shape.ndim != 2 or shape.shape[1] != 3:
        raise ValueError("landmark_shape_3d object must have shape (n_landmarks, 3).")

    ax.plot(shape[:, 0], shape[:, 1], shape[:, 2], "-o", markersize=3, linewidth=1.0, color="C0")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])


def render_function_1d_object(ax, obj, x=None):
    curve = np.asarray(obj, dtype=float).reshape(-1)

    if x is None:
        x = np.arange(curve.size)

    ax.plot(x, curve, linewidth=1.2, color="C0")
    ax.set_xlabel("t")
    ax.set_ylabel("f(t)")


def render_function_2d_object(ax, obj):
    curve = np.asarray(obj, dtype=float)

    if curve.ndim != 2 or curve.shape[1] != 2:
        raise ValueError("function_2d object must have shape (n_grid, 2).")

    ax.plot(curve[:, 0], curve[:, 1], linewidth=1.2, color="C0")
    ax.set_aspect("equal", adjustable="box")


def render_point_2d_object(ax, obj):
    point = np.asarray(obj, dtype=float).reshape(-1)

    if point.size != 2:
        raise ValueError("2D point object must have length 2.")

    ax.scatter([point[0]], [point[1]], s=60, color="C0")
    ax.set_aspect("equal", adjustable="box")


def render_point_3d_object(ax, obj):
    point = np.asarray(obj, dtype=float).reshape(-1)

    if point.size != 3:
        raise ValueError("3D point object must have length 3.")

    ax.scatter([point[0]], [point[1]], [point[2]], s=60, color="C0")


#######################################################################
# Renderer lookup

DISTRIBUTION_RENDERERS: dict[str, Renderer] = {
    "euclidean_2d": render_euclidean_2d_distribution,
    "euclidean_3d": render_euclidean_3d_distribution,
    "function_1d": render_function_1d_distribution,
    "function_2d": render_function_2d_distribution,
    "sphere_3d": render_sphere_3d_distribution,
    "r2": render_euclidean_2d_distribution,
    "r3": render_euclidean_3d_distribution,
    "sphere": render_sphere_3d_distribution,
}

OBJECT_RENDERERS: dict[str, Renderer] = {
    "graph": render_graph_object,
    "network": render_graph_object,
    "landmark_shape_2d": render_landmark_shape_2d_object,
    "landmark_shape_3d": render_landmark_shape_3d_object,
    "shape_2d": render_landmark_shape_2d_object,
    "shape_3d": render_landmark_shape_3d_object,
    "function_1d": render_function_1d_object,
    "function_2d": render_function_2d_object,
    "euclidean_2d": render_point_2d_object,
    "euclidean_3d": render_point_3d_object,
    "r2": render_point_2d_object,
    "r3": render_point_3d_object,
    "sphere_3d": render_point_3d_object,
    "sphere": render_point_3d_object,
}


def get_distribution_renderer(object_type):
    if object_type is None:
        return None

    if callable(object_type):
        return object_type

    return DISTRIBUTION_RENDERERS.get(object_type.lower())


def get_object_renderer(object_type):
    if object_type is None:
        return None

    if callable(object_type):
        return object_type

    return OBJECT_RENDERERS.get(object_type.lower())


def require_distribution_renderer(object_type):
    renderer = get_distribution_renderer(object_type)

    if renderer is None:
        raise ValueError(
            f"No built-in full distribution renderer for object_type={object_type!r}. "
            "Use a supported plottable type or provide a custom renderer."
        )

    return renderer


def require_object_renderer(object_type):
    renderer = get_object_renderer(object_type)

    if renderer is None:
        raise ValueError(
            f"No built-in representative object renderer for object_type={object_type!r}. "
            "Provide a custom object renderer with signature renderer(ax, obj)."
        )

    return renderer
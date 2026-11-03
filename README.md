# Depth-Based Visualization Tool

## Table of Content

The package is composed of 

- Object-oriented data renderers: `renderers.py`
- Output layout: `layout.py`



## Data Renderer

### Full Distribution Renderers

1. 2D Euclidean data
   - Data shape: (n, 2)
   - View: scatter plot

2. 3D Euclidean data
   - Data shape: (n, 3)
   - View: 3D scatter plot

3. 1D Functional data
   - Object shape: (n_functions, n_grid)
   - View: overlaid curves f(t)

4. 2D functional data
   - Object shape: (n_functions, n_grid, 2)
   - View: overlaid planar curves (x(t), y(t))

5. Sphere-valued point data
   - Object shape: (n, 3), with points on $S^2$
   - View: points on 3D sphere

### Representative Object Renderers
1. High-dimensional Euclidean data
   - Data shape: (n, p), p > 3
   - View: selected objects only or error unless custom renderer is provided
  
2. Landmark shape data
   - Each object: (n_landmarks, 2) or (n_landmarks, 3)
   - View: selected landmark shapes only

3. Graph-valued data
   - Each object: graph
   - View: selected graph objects only
   - Optional: same node layout if provided

4. General manifold-valued data
   - If not sphere-valued S^2 or circle-valued S^1
   - View: selected objects only, via custom renderer


## Layout

## Visualization

Use `fontsize=` to set figure text size in points. The default is 14;
for manuscript figures, start with 16 and check readability at the final
printed size.

```python
from depthdistviz.visualization import depth_based_distribution_plot

fig, axes = depth_based_distribution_plot(
    depth,
    objects=objects,
    object_type="euclidean_2d",
    fontsize=16,
)
```

The setting applies to all panel titles, axis labels, tick labels, colorbar
text, legends, and annotations, including those drawn by custom renderers.
It affects only the returned figure, without changing global Matplotlib settings.

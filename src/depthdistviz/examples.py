import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

from depthdistviz.depth import metric_halfspace_depth
from depthdistviz.distances import pairwise_distance_matrix
from depthdistviz.visualization import depth_based_distribution_plot

iris = load_iris()

# Each row is one flower.
objects = iris.data[:, :2]

# Euclidean distance is the default for numeric data.
distance_matrix = pairwise_distance_matrix(objects)
depth = metric_halfspace_depth(distance_matrix)

fig, axes = depth_based_distribution_plot(
    depth,
    objects=objects,
    object_type="euclidean_2d",
    cmap="Blues",
    figsize=(12, 7),
    fontsize=16,
)


plt.show()

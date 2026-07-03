import numpy as np

def gaussian_kde_2d(points, grid_x, grid_y, bandwidth=50.0):
    xx, yy = np.meshgrid(grid_x, grid_y)
    density = np.zeros_like(xx)
    for px, py, w in points:
        density += w * np.exp(-((xx-px)**2 + (yy-py)**2) / (2*bandwidth**2))
    return density / (2 * np.pi * bandwidth**2 * len(points))

"""Spatial-coverage ordering: interleave an image grid so early PROSAC samples cover the image.

Generated from notebooks/reliability_vo.ipynb (same definitions as the notebook)."""

import numpy as np


def spatial_order(score, p, W, H, gx=8, gy=4):
    # Interleave an 8x4 image grid: the best match of every cell first, then every cell's second best, and so on.
    cell = np.clip((p[:, 0] / W * gx).astype(int), 0, gx - 1) * gy + np.clip((p[:, 1] / H * gy).astype(int), 0, gy - 1)
    order = np.lexsort((-score, cell)); cells = cell[order]
    r = np.zeros(len(order), int)
    for i in range(1, len(order)): r[i] = r[i - 1] + 1 if cells[i] == cells[i - 1] else 0
    rank = np.empty(len(order), int); rank[order] = r
    return np.lexsort((-score, rank))

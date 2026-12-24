"""Permanent coverage union. Rows increase with world y, columns with world x."""
import numpy as np

from .config import WORLD
from .polling import lens_mask

_SCALE = WORLD.fine // WORLD.grid
_CENTERS = (np.arange(WORLD.fine) + .5) * (WORLD.span_m / WORLD.fine)


def update_coverage(cov400, start, end, radius_m, *, with_area=False):
    """Rasterize only the bounding box of the intersection. Return new cell count."""
    lower = np.maximum(start, end) - radius_m
    upper = np.minimum(start, end) + radius_m
    x0, y0 = np.searchsorted(_CENTERS, lower, side="left")
    x1, y1 = np.searchsorted(_CENTERS, upper, side="right")
    x, y = _CENTERS[None, x0:x1], _CENTERS[y0:y1, None]

    patch = cov400[y0:y1, x0:x1]
    footprint = lens_mask(x, y, start, end, radius_m)
    count = int(np.count_nonzero(footprint & ~patch))
    patch |= footprint
    return (count, int(footprint.sum())) if with_area else count


def aggregate(cov400):
    """Exact count in each 10 by 10 block, range 0..100 inclusive."""
    blocks = cov400.reshape(WORLD.grid, _SCALE, WORLD.grid, _SCALE)
    return blocks.sum(axis=(1, 3), dtype=np.uint8)

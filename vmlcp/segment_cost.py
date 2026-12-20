"""Original GIS line-integral cost interface (ported for compatibility).

Ported from https://github.com/williamsonedward88/GIS-.git
(`adaptive_lcp/core/cost/segment_cost.py` and `core/cost/base.py`) so arbitrary
world-coordinate endpoints, optional direction models and any-angle searches use
the exact same charging rule as the original repository.

Cost = sum_k C_k * P_k(theta) * L_k over the cells crossed by the segment.
World coordinates follow GDAL GeoTrack convention:
  x = x0 + (col + 0.5) * dx
  y = y0 + (row + 0.5) * dy
with dx > 0 and dy < 0 for north-up rasters.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class GeoTransform:
    """Same semantics as the original GIS GeoTransform."""
    x0: float
    dx: float
    y0: float
    dy: float

    @classmethod
    def from_affine(cls, transform) -> "GeoTransform":
        """Build from a rasterio Affine (no rotation supported)."""
        if abs(float(transform.b)) > 1e-9 or abs(float(transform.d)) > 1e-9:
            raise ValueError("Rotated rasters are not supported.")
        return cls(float(transform.c), float(transform.a),
                   float(transform.f), float(transform.e))

    def pixel_to_world(self, col: float, row: float) -> tuple[float, float]:
        return (self.x0 + (col + 0.5) * self.dx,
                self.y0 + (row + 0.5) * self.dy)

    def world_to_pixel(self, x: float, y: float) -> tuple[float, float]:
        return ((x - self.x0) / self.dx,
                (y - self.y0) / self.dy)


@dataclass
class CostGrid:
    cost: np.ndarray
    gt: GeoTransform
    crs_wkt: str = ""
    name: str = "cost"

    @property
    def shape(self) -> tuple[int, int]:
        return self.cost.shape

    @property
    def min_cost(self) -> float:
        v = self.cost[np.isfinite(self.cost)]
        return float(v.min()) if v.size else 1.0


class DirectionModel:
    """Base direction penalty model (identity by default, same as original)."""

    def __init__(self, k_up: float = 0.0, k_down: float = 0.0):
        self.k_up = k_up
        self.k_down = k_down

    def multiplier(self, theta: float, rows, cols):
        return 1.0

    def is_identity(self) -> bool:
        return self.k_up == 0.0 and self.k_down == 0.0


def sample_cells(p0, p1, grid, step_frac: float = 0.25):
    """Sample p0->p1; returns (rows, cols, ds, L) or None if out of grid."""
    x0, y0 = p0
    x1, y1 = p1
    length = math.hypot(x1 - x0, y1 - y0)
    if length == 0.0:
        return None

    gt = grid.gt
    px = min(abs(gt.dx), abs(gt.dy))
    n = max(2, int(math.ceil(length / (px * step_frac))) + 1)

    t = np.linspace(0.0, 1.0, n)
    xs = x0 + (x1 - x0) * t
    ys = y0 + (y1 - y0) * t

    cols = np.floor((xs - gt.x0) / gt.dx).astype(np.int64)
    rows = np.floor((ys - gt.y0) / gt.dy).astype(np.int64)

    H, W = grid.cost.shape
    if (rows < 0).any() or (rows >= H).any() or (cols < 0).any() or (cols >= W).any():
        return None

    return rows, cols, length / (n - 1), length


def segment_cost(p0, p1, grid, direction_model=None, step_frac: float = 0.25) -> float:
    """Length-weighted cost through crossed cells (original charging rule)."""
    return trace_segment_cost(p0, p1, grid, direction_model)[0]


def line_of_sight(p0, p1, grid, step_frac: float = 0.5) -> bool:
    """Passability check using the same obstacle rule as charging."""
    return trace_segment_cost(p0, p1, grid)[1]


def trace_segment_cost(p0, p1, grid, direction_model=None):
    """Traverse cells touched by the segment; return (total_cost, passable)."""
    x0, y0 = p0
    x1, y1 = p1
    gt = grid.gt
    costs = grid.cost
    H, W = costs.shape
    fc0, fr0 = gt.world_to_pixel(x0, y0)
    fc1, fr1 = gt.world_to_pixel(x1, y1)
    inf = math.inf
    if not all(map(math.isfinite, (fc0, fr0, fc1, fr1))):
        return inf, False

    c, r = math.floor(fc0), math.floor(fr0)
    end_c, end_r = math.floor(fc1), math.floor(fr1)
    if not (0 <= r < H and 0 <= c < W and 0 <= end_r < H and 0 <= end_c < W):
        return inf, False
    if not (math.isfinite(costs[r, c]) and math.isfinite(costs[end_r, end_c])):
        return inf, False

    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length == 0.0:
        return 0.0, True

    dc, dr = fc1 - fc0, fr1 - fr0
    step_c = int(dc > 0) - int(dc < 0)
    step_r = int(dr > 0) - int(dr < 0)
    c_offset, r_offset = int(dc > 0), int(dr > 0)

    # Tolerance for corner rounding; includes coordinate conversion error.
    corner_tol = 1e-12
    if step_c and step_r:
        corner_tol += 4 * max(math.ulp(x0), math.ulp(x1)) / abs(dx)
        corner_tol += 4 * max(math.ulp(y0), math.ulp(y1)) / abs(dy)
        corner_tol = min(corner_tol, 1e-8)

    rows, cols, fractions = [], [], []
    total = 0.0
    t = 0.0
    while True:
        # Compute crossings directly from grid boundaries to avoid drift.
        t_c = (c + c_offset - fc0) / dc if step_c else inf
        t_r = (r + r_offset - fr0) / dr if step_r else inf
        t_next = min(t_c, t_r, 1.0)
        value = float(costs[r, c])
        if not math.isfinite(value):
            return inf, False

        fraction = t_next - t
        if direction_model is None:
            total += value * fraction
        elif fraction > 0:
            rows.append(r)
            cols.append(c)
            fractions.append(fraction)

        if t_next == 1.0:
            # Endpoint exactly on a corner: validate both adjacent cells too.
            if r != end_r and c != end_c:
                if not (math.isfinite(costs[end_r, c]) and math.isfinite(costs[r, end_c])):
                    return inf, False
            break

        t = t_next
        if abs(t_c - t_r) <= corner_tol:
            next_r, next_c = r + step_r, c + step_c
            if not (0 <= next_r < H and 0 <= next_c < W):
                return inf, False
            if not (math.isfinite(costs[next_r, c]) and math.isfinite(costs[r, next_c])):
                return inf, False
            r, c = next_r, next_c
        elif t_r < t_c:
            r += step_r
        else:
            c += step_c
        if not (0 <= r < H and 0 <= c < W):
            return inf, False

    if direction_model is not None:
        row_indices, col_indices = np.asarray(rows), np.asarray(cols)
        factors = direction_model.multiplier(math.atan2(dy, dx), row_indices, col_indices)
        rates = costs[row_indices, col_indices].astype(np.float64) * factors
        total = float(np.dot(rates, fractions))

    total *= length
    return (total, True) if math.isfinite(total) else (inf, False)


def load_grid(path) -> CostGrid:
    """Load the project raster as a compatibility CostGrid."""
    from .geo import read_cost
    c, _, tr, crs = read_cost(path)
    return CostGrid(cost=c, gt=GeoTransform.from_affine(tr),
                    crs_wkt=crs.to_wkt() if crs is not None else "", name=str(path))

"""World-coordinate point-to-point searches with original GIS semantics.

Supplements the cell-based `vmlcp.search.solve` with what the original GIS
repository supports and the project previously lacked:
  * arbitrary world-coordinate entries/exits (off cell centres), with
    `segment_cost` enter/tail segments;
  * optional `DirectionModel` passed through to segment charging;
  * any-angle A* (Theta*-style shortcutting) ported from the original repo.

Ported from https://github.com/williamsonedward88/GIS-.git
(`adaptive_lcp/core/solver/astar.py` and `any_angle_astar.py`).
"""
from __future__ import annotations

import heapq
import math
import time

import numpy as np

from .segment_cost import (
    CostGrid,
    GeoTransform,
    segment_cost,
    trace_segment_cost,
)

NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1),
             (0, -1),           (0, 1),
             (1, -1),  (1, 0),  (1, 1)]

_MAX_TABLE_BYTES = 400 * 1024 * 1024


def as_cost_grid(cost, transform=None, crs_wkt: str = "", name: str = "cost") -> CostGrid:
    """Coerce (cost array + Affine/GeoTransform) or CostGrid into CostGrid."""
    if isinstance(cost, CostGrid):
        return cost
    if isinstance(transform, GeoTransform):
        gt = transform
    elif transform is not None and hasattr(transform, "a"):
        gt = GeoTransform.from_affine(transform)
    else:
        raise TypeError("transform must be a rasterio Affine or GeoTransform")
    return CostGrid(cost=np.asarray(cost, dtype=np.float32), gt=gt,
                    crs_wkt=crs_wkt, name=name)


def _is_identity_direction(dm) -> bool:
    if dm is None:
        return True
    try:
        return bool(dm.is_identity())
    except Exception:
        return False


def build_edge_tables(grid: CostGrid, direction_model=None):
    """Precompute cell-centre neighbour costs (disabled for non-identity models)."""
    if not _is_identity_direction(direction_model):
        return None

    H, W = grid.cost.shape
    if H * W * 8 * 8 > _MAX_TABLE_BYTES:
        return None

    gt = grid.gt
    dx, dy = gt.dx, gt.dy
    if dx <= 0 or dy >= 0:
        return None
    cost = grid.cost.astype(np.float64)
    cost[~np.isfinite(cost)] = np.inf
    pad = np.pad(cost, 1, constant_values=np.inf)
    tables = {}

    for dr, dc in NEIGHBORS:
        half_length = 0.5 * math.hypot(dc * dx, dr * dy)
        neighbor = pad[1 + dr: 1 + dr + H, 1 + dc: 1 + dc + W]
        tbl = half_length * (cost + neighbor)
        if dr != 0 and dc != 0:
            n1 = pad[1 + dr: 1 + dr + H, 1: 1 + W]
            n2 = pad[1: 1 + H, 1 + dc: 1 + dc + W]
            tbl[(n1 == np.inf) | (n2 == np.inf)] = np.inf
        tables[(dr, dc)] = tbl
    return tables


def _center(grid: CostGrid, r: int, c: int) -> tuple[float, float]:
    return grid.gt.pixel_to_world(c, r)


def solve_points(cost, transform, entries, exits, direction_model=None,
                 astar: bool = True):
    """A*/Dijkstra between arbitrary world-coordinate points.

    Returns a dict {path (world coords), cells, cost, expanded, length, solver}
    or None when unreachable. `entries`/`exits` are iterables of (x, y).
    Pass the cost array and a rasterio Affine (or GeoTransform), or a CostGrid.
    """
    t0 = time.perf_counter()
    grid = as_cost_grid(cost, transform)
    cost_arr = grid.cost
    gt = grid.gt
    H, W = cost_arr.shape

    def to_cell(x, y):
        return (int(math.floor((y - gt.y0) / gt.dy)),
                int(math.floor((x - gt.x0) / gt.dx)))

    def in_grid(r, c):
        return 0 <= r < H and 0 <= c < W

    starts = [(float(x), float(y)) for x, y in entries
              if in_grid(*to_cell(x, y)) and np.isfinite(cost_arr[to_cell(x, y)])]
    goals = [(float(x), float(y)) for x, y in exits
             if in_grid(*to_cell(x, y)) and np.isfinite(cost_arr[to_cell(x, y)])]
    if not starts or not goals:
        return None

    tables = build_edge_tables(grid, direction_model)
    goal_cells = {to_cell(x, y) for (x, y) in goals}
    goal_pts = [_center(grid, r, c) for (r, c) in goal_cells]
    cmin = grid.min_cost if astar and _is_identity_direction(direction_model) else 0.0

    if cmin == 0.0:
        def h(r, c):
            return 0.0
    elif len(goal_pts) == 1:
        gx, gy = goal_pts[0]
        def h(r, c):
            x, y = _center(grid, r, c)
            return math.hypot(x - gx, y - gy) * cmin
    else:
        def h(r, c):
            x, y = _center(grid, r, c)
            return min(math.hypot(x - gx, y - gy) for gx, gy in goal_pts) * cmin

    g, parent, source_entry = {}, {}, {}
    heap = []
    k = 0
    for x, y in starts:
        r, c = to_cell(x, y)
        entry_point = (x, y)
        cell_center = _center(grid, r, c)
        enter = 0.0
        if entry_point != cell_center:
            enter = segment_cost(entry_point, cell_center, grid, direction_model)
            if not math.isfinite(enter):
                continue
        if enter < g.get((r, c), math.inf):
            g[(r, c)] = enter
            parent[(r, c)] = None
            source_entry[(r, c)] = entry_point
            heapq.heappush(heap, (enter + h(r, c), k, enter, r, c))
            k += 1

    closed = set()
    visited = 0
    found = None
    push, pop = heapq.heappush, heapq.heappop
    INF = math.inf

    while heap:
        _, _, gc, r, c = pop(heap)
        if (r, c) in closed or gc > g.get((r, c), INF):
            continue
        closed.add((r, c))
        visited += 1
        if (r, c) in goal_cells:
            found = (r, c)
            break

        if tables is not None:
            for dr, dc in NEIGHBORS:
                nr, nc = r + dr, c + dc
                if nr < 0 or nr >= H or nc < 0 or nc >= W:
                    continue
                step = tables[(dr, dc)][r, c]
                if not (step < INF):
                    continue
                ng = gc + step
                if ng < g.get((nr, nc), INF):
                    g[(nr, nc)] = ng
                    parent[(nr, nc)] = (r, c)
                    push(heap, (ng + h(nr, nc), k, ng, nr, nc))
                    k += 1
        else:
            x0w, y0w = _center(grid, r, c)
            for dr, dc in NEIGHBORS:
                nr, nc = r + dr, c + dc
                if nr < 0 or nr >= H or nc < 0 or nc >= W:
                    continue
                if not np.isfinite(cost_arr[nr, nc]):
                    continue
                if dr and dc:
                    if not (np.isfinite(cost_arr[r, nc]) and np.isfinite(cost_arr[nr, c])):
                        continue
                x1w, y1w = _center(grid, nr, nc)
                step = segment_cost((x0w, y0w), (x1w, y1w), grid, direction_model)
                if not math.isfinite(step):
                    continue
                ng = gc + step
                if ng < g.get((nr, nc), INF):
                    g[(nr, nc)] = ng
                    parent[(nr, nc)] = (r, c)
                    push(heap, (ng + h(nr, nc), k, ng, nr, nc))
                    k += 1

    if found is None:
        return None

    cells = []
    cur = found
    while cur is not None:
        cells.append(cur)
        cur = parent[cur]
    cells.reverse()

    start_pt = source_entry[cells[0]]
    end_pt = next(((x, y) for (x, y) in goals if to_cell(x, y) == cells[-1]),
                  _center(grid, cells[-1][0], cells[-1][1]))
    path = [start_pt] + [_center(grid, r, c) for (r, c) in cells] + [end_pt]
    length = sum(math.hypot(path[i + 1][0] - path[i][0],
                            path[i + 1][1] - path[i][1])
                 for i in range(len(path) - 1))

    goal_center = _center(grid, found[0], found[1])
    tail_cost = 0.0
    if goal_center != end_pt:
        tail_cost = segment_cost(goal_center, end_pt, grid, direction_model)
        if not math.isfinite(tail_cost):
            return None

    return dict(path=path, cells=[tuple(cell) for cell in cells],
                cost=g[found] + tail_cost, expanded=visited, length=length,
                solver="astar" if astar else "dijkstra",
                runtime=time.perf_counter() - t0)


def any_angle_points(cost, transform, entries, exits, direction_model=None):
    """Any-angle A* (Theta* shortcutting) for world-coordinate endpoints."""
    t0 = time.perf_counter()
    grid = as_cost_grid(cost, transform)
    cost_arr = grid.cost
    gt = grid.gt
    H, W = cost_arr.shape

    def to_cell(x, y):
        return (int(math.floor((y - gt.y0) / gt.dy)),
                int(math.floor((x - gt.x0) / gt.dx)))

    def in_grid(r, c):
        return 0 <= r < H and 0 <= c < W

    starts = [(float(x), float(y)) for x, y in entries
              if in_grid(*to_cell(x, y)) and np.isfinite(cost_arr[to_cell(x, y)])]
    goals = [(float(x), float(y)) for x, y in exits
             if in_grid(*to_cell(x, y)) and np.isfinite(cost_arr[to_cell(x, y)])]
    if not starts or not goals:
        return None

    goal_cells = {to_cell(x, y) for (x, y) in goals}
    goal_pts = [_center(grid, r, c) for (r, c) in goal_cells]
    cmin = grid.min_cost if _is_identity_direction(direction_model) else 0.0

    if len(goal_pts) == 1:
        gx, gy = goal_pts[0]
        def h(r, c):
            x, y = _center(grid, r, c)
            return math.hypot(x - gx, y - gy) * cmin
    else:
        def h(r, c):
            x, y = _center(grid, r, c)
            return min(math.hypot(x - gx, y - gy) for gx, gy in goal_pts) * cmin

    g, parent, anchors, source_entry = {}, {}, {}, {}
    heap = []
    k = 0
    for x, y in starts:
        r, c = to_cell(x, y)
        entry_point = (x, y)
        cell_center = _center(grid, r, c)
        enter = 0.0
        if entry_point != cell_center:
            enter = segment_cost(entry_point, cell_center, grid, direction_model)
            if not math.isfinite(enter):
                continue
        if enter < g.get((r, c), math.inf):
            g[(r, c)] = enter
            parent[(r, c)] = None
            anchors[(r, c)] = cell_center
            source_entry[(r, c)] = entry_point
            heapq.heappush(heap, (enter + h(r, c), k, enter, r, c))
            k += 1

    closed = set()
    visited = 0
    found = None
    push, pop = heapq.heappush, heapq.heappop
    INF = math.inf

    while heap:
        _, _, gc, r, c = pop(heap)
        if (r, c) in closed or gc > g.get((r, c), INF):
            continue
        closed.add((r, c))
        visited += 1
        if (r, c) in goal_cells:
            found = (r, c)
            break

        p = parent[(r, c)]
        s_anchor = anchors.get((r, c), _center(grid, r, c))
        for dr, dc in NEIGHBORS:
            nr, nc = r + dr, c + dc
            if not in_grid(nr, nc) or (nr, nc) in closed:
                continue
            nb_center = _center(grid, nr, nc)
            step_cost, step_ok = trace_segment_cost(s_anchor, nb_center, grid, direction_model)
            best_cost = gc + step_cost if step_ok else INF
            best_parent = (r, c)
            if p is not None:
                cross_cost, cross_ok = trace_segment_cost(anchors[p], nb_center, grid, direction_model)
                if cross_ok:
                    cross_total = g[p] + cross_cost
                    if cross_total <= best_cost:
                        best_cost = cross_total
                        best_parent = p
            if best_cost < g.get((nr, nc), INF):
                g[(nr, nc)] = best_cost
                parent[(nr, nc)] = best_parent
                anchors[(nr, nc)] = nb_center
                push(heap, (best_cost + h(nr, nc), k, best_cost, nr, nc))
                k += 1

    if found is None:
        return None

    cells = []
    cur = found
    while cur is not None:
        cells.append(cur)
        cur = parent[cur]
    cells.reverse()

    path = [source_entry[cells[0]]] + [_center(grid, r, c) for r, c in cells]
    end_pt = next(((x, y) for (x, y) in goals if to_cell(x, y) == cells[-1]),
                  _center(grid, *cells[-1]))
    path.append(end_pt)

    goal_center = _center(grid, *found)
    tail_cost = 0.0
    if goal_center != end_pt:
        tail_cost = segment_cost(goal_center, end_pt, grid, direction_model)
        if not math.isfinite(tail_cost):
            return None

    length = sum(math.hypot(x2 - x1, y2 - y1)
                 for (x1, y1), (x2, y2) in zip(path, path[1:]))
    return dict(path=path, cells=[tuple(cell) for cell in cells],
                cost=g[found] + tail_cost, expanded=visited, length=length,
                solver="any_angle", runtime=time.perf_counter() - t0)

"""Tests for original-GIS-compatible line cost, world endpoints and any-angle."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from vmlcp.segment_cost import (
    CostGrid,
    GeoTransform,
    line_of_sight,
    segment_cost,
)
from vmlcp.point_search import any_angle_points, solve_points

ORIG_DIR = Path(r"D:/pku/gis/_external/GIS_original")


class DoubleModel:
    """Toy non-identity direction model: doubles every segment cost."""

    def multiplier(self, theta, rows, cols):
        return 2.0

    def is_identity(self):
        return False


def make_grid(cost, x0=0.0, dx=1.0, y0=3.0, dy=-1.0):
    return CostGrid(np.asarray(cost, dtype=np.float32),
                    GeoTransform(x0, dx, y0, dy))


def test_segment_cost_axis_and_block():
    grid = make_grid(np.full((5, 5), 2.0))
    assert math.isclose(segment_cost((0.5, 2.5), (4.5, 2.5), grid), 8.0)
    cost = np.full((5, 5), 2.0, dtype=np.float32)
    cost[2, 2] = np.inf
    grid = make_grid(cost)
    assert segment_cost((0.5, 0.5), (4.5, 4.5), grid) == math.inf
    assert not line_of_sight((0.5, 0.5), (4.5, 4.5), grid)


def test_solve_points_off_center_enter_segment():
    grid = make_grid(np.ones((2, 3)))
    s = (0.25, grid.gt.pixel_to_world(0, 0)[1])     # 0.25 m inside cell (0,0)
    t = grid.gt.pixel_to_world(2, 1)
    r = solve_points(grid.cost, grid.gt, [s], [t])
    assert r is not None
    assert r["cost"] == pytest.approx(0.25 + math.sqrt(2) + 1.0)
    assert r["path"][0] == s and r["path"][-1] == t
    assert r["solver"] == "astar"
    d = solve_points(grid.cost, grid.gt, [s], [t], astar=False)
    assert d["cost"] == pytest.approx(r["cost"])


def test_direction_model_doubles_cost():
    grid = make_grid(np.ones((3, 3)))
    s = grid.gt.pixel_to_world(0, 0)
    t = grid.gt.pixel_to_world(2, 2)
    base = solve_points(grid.cost, grid.gt, [s], [t])
    dm = DoubleModel()
    twice = solve_points(grid.cost, grid.gt, [s], [t], direction_model=dm)
    assert twice["cost"] == pytest.approx(2.0 * base["cost"])
    assert math.isclose(segment_cost(s, t, grid, dm), 2.0 * segment_cost(s, t, grid))


def test_any_angle_matches_original_known_cost():
    grid = make_grid(np.array([[1, 8, 8], [1, 1, 8]], dtype=np.float32),
                     x0=0.0, dx=1.0, y0=2.0, dy=-1.0)
    r = any_angle_points(grid.cost, grid.gt, [(0.5, 1.5)], [(2.5, 0.5)])
    assert r is not None
    assert (1.5, 0.5) in r["path"]
    assert math.isclose(r["cost"], 4.5 + math.sqrt(2))
    # Identity default direction model is usable as a plain object too.
    from vmlcp.segment_cost import DirectionModel
    r2 = any_angle_points(grid.cost, grid.gt, [(0.5, 1.5)], [(2.5, 0.5)],
                          direction_model=DirectionModel())
    assert math.isclose(r2["cost"], r["cost"])


@pytest.mark.skipif(not ORIG_DIR.exists(), reason="original GIS repo not present")
def test_equivalence_with_original_repo():
    sys.path.insert(0, str(ORIG_DIR))
    from adaptive_lcp.core.types import CostGrid as OGrid, GeoTransform as OGT, PathProblem
    from adaptive_lcp.core.cost.segment_cost import segment_cost as o_seg
    from adaptive_lcp.core.solver.astar import AStarSolver
    from adaptive_lcp.core.solver.dijkstra import DijkstraSolver
    from adaptive_lcp.core.solver.any_angle_astar import AnyAngleAStarSolver

    rng = np.random.default_rng(7)
    H, W = 14, 16
    cost = rng.uniform(1.0, 30.0, (H, W)).astype(np.float32)
    cost[4:10, 7] = np.inf
    cost[11, 3:12] = np.inf
    gt = GeoTransform(500000.0, 10.0, 4000000.0, -12.0)
    ogt = OGT(gt.x0, gt.dx, gt.y0, gt.dy)
    grid = CostGrid(cost, gt)
    ogrid = OGrid(cost.copy(), ogt)

    pts = [(float(x), float(y)) for x, y in
           np.column_stack([rng.uniform(gt.x0 + 1, gt.x0 + W * gt.dx - 1, 12),
                            rng.uniform(gt.y0 - H * abs(gt.dy) + 1, gt.y0 - 1, 12)])]
    # arbitrary off-centre segments, with and without direction model
    for i in range(0, len(pts) - 1, 2):
        p0, p1 = pts[i], pts[i + 1]
        a = segment_cost(p0, p1, grid)
        b = o_seg(p0, p1, ogrid)
        assert a == pytest.approx(b, rel=1e-12, abs=1e-12)
        dm = DoubleModel()
        assert segment_cost(p0, p1, grid, dm) == pytest.approx(
            o_seg(p0, p1, ogrid, dm), rel=1e-12, abs=1e-12)

    # reachable, off-centre endpoint pairs inside free region
    entries = [(gt.x0 + 2.3, gt.y0 - 15.0), (gt.x0 + W * gt.dx - 40.0, gt.y0 - 20.0)]
    exits = [(gt.x0 + W * gt.dx - 3.5, gt.y0 - H * abs(gt.dy) + 15.0)]
    problem = PathProblem(ogrid, entries, exits)
    for name, o_solver, ours in [
        ("dijkstra", DijkstraSolver(), lambda: solve_points(grid.cost, grid.gt, entries, exits, astar=False)),
        ("astar", AStarSolver(), lambda: solve_points(grid.cost, grid.gt, entries, exits, astar=True)),
        ("any_angle", AnyAngleAStarSolver(), lambda: any_angle_points(grid.cost, grid.gt, entries, exits)),
    ]:
        orr = o_solver.solve(problem)
        rr = ours()
        if not orr.ok:
            assert rr is None, name
            continue
        assert rr is not None, name
        assert rr["cost"] == pytest.approx(orr.total_cost, rel=1e-10, abs=1e-8), name
        assert rr["expanded"] == orr.visited, name
        assert rr["length"] == pytest.approx(orr.length, rel=1e-10, abs=1e-8), name

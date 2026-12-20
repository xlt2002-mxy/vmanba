"""Verify the reference cost rule against the original GIS repository.

Original repo: https://github.com/williamsonedward88/GIS-.git
Checks:
  * all cases in real/cases.json: project cell Dijkstra/A* == original costs
    and expanded counts (exact);
  * random off-centre segments (with/without direction model) and arbitrary
    world-coordinate A*/Dijkstra/any-angle searches match the original repo.
Run: python experiments/verify_original_cost_rule.py [--orig-dir PATH] [--cost PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from vmlcp.geo import read_cost
from vmlcp.point_search import any_angle_points, solve_points
from vmlcp.search import solve
from vmlcp.segment_cost import CostGrid as PCostGrid, GeoTransform as PGeoTransform, segment_cost as p_segment_cost


class DoubleModel:
    def multiplier(self, theta, rows, cols):
        return 2.0

    def is_identity(self):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig-dir", default=r"D:/pku/gis/_external/GIS_original")
    ap.add_argument("--cost", default=r"D:/pku/gis/cost.tif")
    a = ap.parse_args()

    orig = Path(a.orig_dir).resolve()
    sys.path.insert(0, str(orig))
    from adaptive_lcp.core.types import CostGrid, GeoTransform, PathProblem
    from adaptive_lcp.core.cost.segment_cost import segment_cost as o_segment_cost
    from adaptive_lcp.core.solver.registry import get_solver

    c, valid, tr, crs = read_cost(a.cost)
    gt = GeoTransform(tr.c, tr.a, tr.f, tr.e)
    grid = CostGrid(cost=c.astype(np.float32), gt=gt)
    pairs = json.loads((orig / "real" / "cases.json").read_text())["pairs"]
    dx, dy = abs(tr.a), abs(tr.e)
    worst = 0.0
    for p in pairs:
        s, t = tuple(p["start_cell"]), tuple(p["end_cell"])
        xs, ys = gt.pixel_to_world(s[1], s[0])
        xt, yt = gt.pixel_to_world(t[1], t[0])
        problem = PathProblem(grid, [(xs, ys)], [(xt, yt)])
        od = get_solver("dijkstra").solve(problem)
        oa = get_solver("astar").solve(problem)
        ours = solve(c, s, t, dx, dy, astar=False)
        ours_a = solve(c, s, t, dx, dy, astar=True)
        assert od.ok and oa.ok and ours is not None and ours_a is not None
        diff = max(abs(od.total_cost - ours["cost"]),
                   abs(oa.total_cost - ours_a["cost"]))
        worst = max(worst, diff)
        assert od.visited == ours["expanded"] and oa.visited == ours_a["expanded"]
        print(f"case {p['id']}: orig={od.total_cost:.8f} ours={ours['cost']:.8f} "
              f"diff={diff:.3e} visited={od.visited}/{ours['expanded']}")
    assert worst < 1e-6, f"cost mismatch: {worst}"
    print(f"PASS cell cases: {len(pairs)}/{len(pairs)}, max |diff|={worst:.3e}")

    # Off-centre / arbitrary world endpoints, direction model, any-angle.
    pgt = PGeoTransform(gt.x0, gt.dx, gt.y0, gt.dy)
    pgrid = PCostGrid(c.astype(np.float32), pgt)
    rng = np.random.default_rng(7)
    pts = [(float(x), float(y)) for x, y in
           np.column_stack([rng.uniform(gt.x0 + 1, gt.x0 + c.shape[1] * tr.a - 1, 12),
                            rng.uniform(gt.y0 - c.shape[0] * abs(tr.e) + 1, gt.y0 - 1, 12)])]
    seg_worst = 0.0
    for i in range(0, len(pts) - 1, 2):
        for dm in (None, DoubleModel()):
            x = p_segment_cost(pts[i], pts[i + 1], pgrid, dm)
            y = o_segment_cost(pts[i], pts[i + 1], grid, dm)
            assert np.isfinite(x) == np.isfinite(y)
            if np.isfinite(x):
                seg_worst = max(seg_worst, abs(x - y))

    entries = [(gt.x0 + 2.3, gt.y0 - 15.0), (gt.x0 + c.shape[1] * tr.a - 40.0, gt.y0 - 20.0)]
    exits = [(gt.x0 + c.shape[1] * tr.a - 3.5, gt.y0 - c.shape[0] * abs(tr.e) + 15.0)]
    problem = PathProblem(grid, entries, exits)
    for name, ours in [
        ("dijkstra", solve_points(pgrid, pgt, entries, exits, astar=False)),
        ("astar", solve_points(pgrid, pgt, entries, exits, astar=True)),
        ("any_angle", any_angle_points(pgrid, pgt, entries, exits)),
    ]:
        orr = get_solver(name).solve(problem)
        assert orr.ok and ours is not None, name
        assert abs(ours["cost"] - orr.total_cost) <= max(1e-8, 1e-10 * orr.total_cost), name
        assert ours["expanded"] == orr.visited, (name, ours["expanded"], orr.visited)
        assert abs(ours["length"] - orr.length) <= max(1e-8, 1e-10 * orr.length), name
        print(f"points[{name}]: cost={ours['cost']:.8f} expanded={ours['expanded']} "
              f"orig_cost={orr.total_cost:.8f} orig_visited={orr.visited}")
    print(f"PASS world points: 3/3 solvers exact, max segment |diff|={seg_worst:.3e}")


if __name__ == "__main__":
    main()

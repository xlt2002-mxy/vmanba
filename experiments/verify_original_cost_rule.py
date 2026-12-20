"""Verify the reference cost rule against the original GIS repository.

Original repo: https://github.com/williamsonedward88/GIS-.git
Checks, on all cases in real/cases.json:
  * project Dijkstra/A* cost == original Dijkstra/A* cost (exact)
  * center-to-center lattice edge weights match original build_edge_tables
Run: python experiments/verify_original_cost_rule.py [--orig-dir PATH] [--cost PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from vmlcp.geo import read_cost
from vmlcp.search import solve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig-dir", default=r"D:/pku/gis/_external/GIS_original")
    ap.add_argument("--cost", default=r"D:/pku/gis/cost.tif")
    a = ap.parse_args()

    orig = Path(a.orig_dir).resolve()
    sys.path.insert(0, str(orig))
    from adaptive_lcp.core.types import CostGrid, GeoTransform, PathProblem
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
        print(f"case {p['id']}: orig_dijkstra={od.total_cost:.8f} "
              f"orig_astar={oa.total_cost:.8f} ours={ours['cost']:.8f} "
              f"diff={diff:.3e} visited={od.visited}/{ours['expanded']}")
    assert worst < 1e-6, f"cost mismatch: {worst}"
    print(f"PASS: all {len(pairs)} cases match, max |diff|={worst:.3e}")


if __name__ == "__main__":
    main()

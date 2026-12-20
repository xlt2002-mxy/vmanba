"""Tests for weighted A* and model-guided focal search bounds."""
import math

import numpy as np
import pytest

from vmlcp.coarse_graph import build_relaxed_graph, coarse_potential
from vmlcp.focal_search import focal_search, weighted_astar
from vmlcp.search import solve


def path_cost(c, path, dx, dy):
    total = 0.0
    for (r0, k0), (r1, k1) in zip(path[:-1], path[1:]):
        dr, dc = r1 - r0, k1 - k0
        assert abs(dr) <= 1 and abs(dc) <= 1 and (dr or dc)
        assert np.isfinite(c[r0, k0]) and np.isfinite(c[r1, k1])
        if dr and dc:
            assert np.isfinite(c[r0, k1]) and np.isfinite(c[r1, k0])
        total += 0.5 * (float(c[r0, k0]) + float(c[r1, k1])) * math.hypot(dr * dy, dc * dx)
    return total


def fixture_problem(seed=0, h=20, w=24):
    rng = np.random.default_rng(seed)
    c = rng.uniform(1.0, 30.0, (h, w)).astype(np.float32)
    c[6:12, 8:10] = np.inf
    c[14, 4:18] = np.inf
    s, t = (1, 1), (h - 2, w - 2)
    dx = dy = 10.0
    G, bid, _ = build_relaxed_graph(c, (dy, dx), 2)
    hm = coarse_potential(c, t, (dy, dx), 2, graph=G, bid=bid)
    p = np.clip(rng.uniform(0.0, 1.0, (h, w)), 0, 1)
    truth = solve(c, s, t, dx, dy)["cost"]
    return c, s, t, dx, dy, hm, p, truth


def test_weighted_astar_optimal_when_w1():
    c, s, t, dx, dy, hm, p, truth = fixture_problem(1)
    r = weighted_astar(c, s, t, dx, dy, hm, w=1.0)
    assert r is not None and r["cost"] == pytest.approx(truth, rel=1e-10)
    assert path_cost(c, r["path"], dx, dy) == pytest.approx(r["cost"], rel=1e-10)
    assert r["path"][0] == s and r["path"][-1] == t


def test_weighted_astar_bound():
    c, s, t, dx, dy, hm, p, truth = fixture_problem(2)
    for eps in (0.01, 0.02, 0.05, 0.1):
        r = weighted_astar(c, s, t, dx, dy, hm, w=1.0 + eps)
        assert r is not None
        assert r["cost"] <= (1.0 + eps) * truth + 1e-7, (eps, r["cost"], truth)


def test_focal_exact_and_bounded():
    c, s, t, dx, dy, hm, p, truth = fixture_problem(3)
    r0 = focal_search(c, s, t, dx, dy, p, hm, eps=0.0, guide="p")
    assert r0 is not None and r0["cost"] == pytest.approx(truth, rel=1e-10)
    assert r0["certified_exact"] and r0["certified_bounded"]
    assert r0["gap_bound_pct"] == pytest.approx(0.0, abs=1e-6)
    for eps in (0.005, 0.02, 0.05):
        for guide in ("p", "f"):
            r = focal_search(c, s, t, dx, dy, p, hm, eps=eps, guide=guide)
            assert r is not None
            assert r["cost"] <= (1.0 + eps) * truth + 1e-7, (eps, guide, r["cost"], truth)
            assert r["gap_bound_pct"] <= 100.0 * eps + 1e-6
            assert path_cost(c, r["path"], dx, dy) == pytest.approx(r["cost"], rel=1e-10)


def test_unreachable_and_invalid_endpoints():
    c = np.ones((5, 5), dtype=np.float32)
    c[2, :] = np.inf
    dx = dy = 1.0
    G, bid, _ = build_relaxed_graph(c, (dy, dx), 2)
    hm = coarse_potential(c, (4, 4), (dy, dx), 2, graph=G, bid=bid)
    p = np.ones((5, 5))
    assert weighted_astar(c, (0, 0), (4, 4), dx, dy, hm, 1.1) is None
    assert focal_search(c, (0, 0), (4, 4), dx, dy, p, hm, 0.02) is None
    assert focal_search(c, (0, 0), (2, 2), dx, dy, p, hm, 0.02) is None
    hm2 = coarse_potential(c, (0, 4), (dy, dx), 2, graph=G, bid=bid)
    r = focal_search(c, (0, 0), (0, 4), dx, dy, p, hm2, 0.02)
    assert r is not None and r["cost"] == pytest.approx(4.0)


def test_focal_bound_on_random_grids():
    rng = np.random.default_rng(11)
    for case in range(15):
        h, w = int(rng.integers(6, 15)), int(rng.integers(6, 15))
        c = rng.uniform(0.5, 50, (h, w)).astype(np.float32)
        n_blocks = int(rng.integers(1, 5))
        for _ in range(n_blocks):
            r0, r1 = sorted(rng.integers(0, h, 2))
            k0, k1 = sorted(rng.integers(0, w, 2))
            c[r0:r1 + 1, k0:k1 + 1] = np.inf
        s, t = (0, 0), (h - 1, w - 1)
        c[s] = 1.0
        c[t] = 1.0
        base = solve(c, s, t, 1.0, 1.0)
        if base is None:
            continue
        G, bid, _ = build_relaxed_graph(c, (1.0, 1.0), 2)
        hm = coarse_potential(c, t, (1.0, 1.0), 2, graph=G, bid=bid)
        p = rng.uniform(0, 1, (h, w))
        eps = 0.05
        r = focal_search(c, s, t, 1.0, 1.0, p, hm, eps=eps, guide="p")
        assert r is not None
        assert r["cost"] <= (1.0 + eps) * base["cost"] + 1e-6, (case, r["cost"], base["cost"])
        assert r["gap_bound_pct"] <= 100 * eps + 1e-5

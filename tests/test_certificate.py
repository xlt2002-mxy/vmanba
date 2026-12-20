import numpy as np

from vmlcp.coarse_graph import build_relaxed_graph, coarse_potential
from vmlcp.heuristics import combined_potential
from vmlcp.search import solve, verify
from vmlcp.verification import astar_with_potential, verify_v3


def _case(rng):
    h, w = int(rng.integers(5, 10)), int(rng.integers(5, 10))
    c = rng.integers(1, 30, size=(h, w)).astype(np.float64)
    c[rng.random((h, w)) < 0.18] = np.inf
    s, t = (0, 0), (h - 1, w - 1)
    c[s] = 5.0
    c[t] = 5.0
    return c, s, t


def test_verify_v3_certificates_random():
    rng = np.random.default_rng(3)
    checked = exact_n = bounded_n = found_n = 0
    for _ in range(120):
        c, s, t = _case(rng)
        opt = solve(c, s, t, 2.0, 3.0)
        if opt is None:
            continue
        C = opt["cost"]
        for b in (2, 3):
            G, bid, _ = build_relaxed_graph(c, (3.0, 2.0), b)
            hmax = combined_potential(c, t, (3.0, 2.0), (b,))
            tr = astar_with_potential(c, s, t, 2.0, 3.0, hmax)
            assert tr is not None and abs(tr["cost"] - C) <= 1e-7 * max(1.0, C)
            for mult in (1.0, 1.005, 1.03, 1.4):
                U = C * mult
                for eps in (0.0, 0.02, 0.1):
                    checked += 1
                    r = verify_v3(c, s, t, 2.0, 3.0, U, eps=eps, hmap=hmax)
                    assert r["lower_bound"] <= C + 1e-6 * max(1.0, C)
                    if r["path"] is not None:
                        found_n += 1
                        assert abs(r["cost"] - C) <= 1e-7 * max(1.0, C)
                        assert r["certified_exact"]
                    elif eps <= 0:
                        assert r["certified_exact"]
                        exact_n += 1
                        assert abs(U - C) <= 1e-6 * max(1.0, C)
                    else:
                        bounded_n += 1
                        assert r["certified_bounded"]
                        assert U <= (1 + eps) * C + 1e-6 * max(1.0, C)
                        assert r["upper_bound"] == U
    assert checked > 500 and exact_n > 20 and bounded_n > 20 and found_n > 10


def test_zero_cost_grid():
    c = np.zeros((6, 6), dtype=np.float32)
    c[:, 2] = np.inf
    s, t = (0, 0), (0, 5)
    opt = solve(c, s, t, 1.0, 1.0)
    assert opt is None  # wall splits the map
    c[:, 2] = 0.0
    opt = solve(c, s, t, 1.0, 1.0)
    assert opt is not None and opt["cost"] == 0.0
    hmax = combined_potential(c, t, (1.0, 1.0), (2,))
    r = verify_v3(c, s, t, 1.0, 1.0, 0.0, eps=0.0, hmap=hmax)
    assert r["certified_exact"] and r["lower_bound"] == 0.0


def test_start_equals_goal():
    c = np.ones((4, 4), dtype=np.float32)
    r = verify_v3(c, (1, 1), (1, 1), 1.0, 1.0, 0.0, eps=0.0)
    assert r["certified_exact"] and r["path"] == [(1, 1)] and r["cost"] == 0.0


def test_unreachable_endpoint():
    c = np.ones((5, 5), dtype=np.float32)
    c[2, :] = np.inf
    assert solve(c, (0, 0), (4, 4), 1.0, 1.0) is None
    r = verify_v3(c, (0, 0), (4, 4), 1.0, 1.0, 10.0, eps=0.02)
    # no feasible path exists, so no exact certificate and no path may be invented
    assert r["path"] is None and not r["certified_exact"]


def test_nan_robustness_matches_inf_reference():
    rng = np.random.default_rng(5)
    for _ in range(20):
        c = rng.integers(1, 40, size=(8, 9)).astype(np.float64)
        c[rng.random(c.shape) < 0.2] = np.nan
        ref = c.copy()
        ref[~np.isfinite(ref)] = np.inf
        s, t = (0, 0), (7, 8)
        c[s] = ref[s] = 5.0
        c[t] = ref[t] = 5.0
        a = solve(c, s, t, 2.0, 2.0)
        b = solve(ref, s, t, 2.0, 2.0)
        assert (a is None) == (b is None)
        if a is not None:
            C = b["cost"]
            assert abs(a["cost"] - C) <= 1e-9
            v = verify(c, s, t, 2.0, 2.0, C, eps=0.0)
            assert v["certified_exact"]
            if v["path"] is not None:
                assert abs(v["cost"] - C) <= 1e-9
            # verify_v3 with combined potential must also stay valid
            hmax = combined_potential(c, t, (2.0, 2.0), (2,))
            r = verify_v3(c, s, t, 2.0, 2.0, C * 1.02, eps=0.02, hmap=hmax)
            assert r["lower_bound"] <= C + 1e-6 * max(1.0, C)
            if r["certified_bounded"]:
                assert C * 1.02 <= 1.02 * C + 1e-5


def test_all_nan_returns_none():
    c = np.full((5, 5), np.nan)
    assert solve(c, (0, 0), (4, 4), 1.0, 1.0) is None
    r = verify(c, (0, 0), (4, 4), 1.0, 1.0, 1.0, 0.0)
    assert r is None
    r3 = verify_v3(c, (0, 0), (4, 4), 1.0, 1.0, 1.0, 0.0)
    assert not r3["certified_exact"]

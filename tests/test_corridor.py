import numpy as np

from vmlcp.corridor import connectivity_threshold, corridor_mask, adaptive_candidate
from vmlcp.guided_search import soft_guided_astar, tiebreak_astar
from vmlcp.search import solve
from vmlcp.coarse_graph import build_relaxed_graph
from vmlcp.heuristics import combined_potential


def _bottleneck_bruteforce(p, c, s, t):
    from scipy.sparse.csgraph import connected_components
    from scipy.ndimage import label as ndlabel  # noqa: F401
    vals = np.unique(p[np.isfinite(c)])[::-1]
    h, w = p.shape
    for v in vals:
        mask = (p >= v) & np.isfinite(c)
        mask[s] = True
        mask[t] = True
        # fine adjacency via solve on zero-cost? use BFS with graph edges
        from collections import deque
        seen = {s}
        dq = deque([s])
        ok = False
        while dq:
            r, k = dq.popleft()
            if (r, k) == t:
                ok = True
                break
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    a, b = r + dr, k + dc
                    if not (0 <= a < h and 0 <= b < w) or not mask[a, b]:
                        continue
                    if dr and dc and not (np.isfinite(c[r, b]) and np.isfinite(c[a, k])):
                        continue
                    if (a, b) not in seen:
                        seen.add((a, b))
                        dq.append((a, b))
        if ok:
            return float(v)
    return None


def test_connectivity_threshold_matches_bruteforce():
    rng = np.random.default_rng(2)
    for _ in range(20):
        h, w = 9, 10
        c = rng.integers(1, 20, size=(h, w)).astype(float)
        c[rng.random((h, w)) < 0.2] = np.inf
        p = rng.random((h, w))
        s, t = (0, 0), (h - 1, w - 1)
        c[s] = c[t] = 3.0
        tau = connectivity_threshold(p, c, s, t)
        ref = _bottleneck_bruteforce(p, c, s, t)
        assert (tau is None) == (ref is None)
        if tau is not None:
            assert abs(tau - ref) < 1e-12


def test_connectivity_forced_endpoints_and_diagonal():
    # Straight high corridor; s/t have low probability but are forced active.
    c = np.ones((5, 5))
    p = np.full((5, 5), 0.01)
    p[2, :] = 0.9
    p[0, 0] = 0.001
    p[4, 4] = 0.001
    # s and t not on corridor; path needs low cells -> check tau reflects bottleneck
    tau = connectivity_threshold(p, c, (0, 0), (4, 4))
    ref = _bottleneck_bruteforce(p, c, (0, 0), (4, 4))
    assert abs(tau - ref) < 1e-12
    # Identical start/goal
    assert connectivity_threshold(p, c, (1, 1), (1, 1)) == 1.0
    # diagonal squeeze blocked by inf orthogonal cells
    c2 = np.full((3, 3), np.inf)
    c2[0, 0] = 1.0
    c2[1, 1] = 1.0
    p2 = np.zeros((3, 3))
    p2[0, 0] = p2[1, 1] = 1.0
    assert connectivity_threshold(p2, c2, (0, 0), (1, 1)) is None  # no valid path


def test_corridor_mask_does_not_bridge_nodata():
    c = np.ones((7, 7))
    c[:, 3] = np.inf
    p = np.ones((7, 7))
    m = corridor_mask(p, c, (1, 1), (1, 5), threshold=0.5, radius=4)
    assert not m[:, 3].any()
    assert m[1, 1] and m[1, 5]
    # solve cannot cross the wall even with wide dilation
    assert solve(c, (1, 1), (1, 5), 1.0, 1.0, mask=m) is None


def test_adaptive_candidate_recovers_path():
    rng = np.random.default_rng(4)
    c = rng.integers(1, 10, size=(15, 15)).astype(float)
    c[7, :] = np.inf
    c[7, 7] = 1.0
    truth = solve(c, (0, 0), (14, 14), 1.0, 1.0)
    p = np.full((15, 15), 0.2)
    p[0:8, 0:2] = 0.95
    p[7, 7] = 0.95
    p[7:15, 13:15] = 0.95
    res, info = adaptive_candidate(p, c, (0, 0), (14, 14), 1.0, 1.0,
                                   lambda m: solve(c, (0, 0), (14, 14), 1.0, 1.0, mask=m))
    assert res is not None and info["attempts"] >= 1
    assert res["cost"] >= truth["cost"] - 1e-9


def test_soft_guidance_and_tiebreak():
    rng = np.random.default_rng(9)
    h, w = 12, 14
    c = rng.integers(1, 30, size=(h, w)).astype(float)
    c[rng.random((h, w)) < 0.15] = np.inf
    s, t = (0, 0), (h - 1, w - 1)
    c[s] = c[t] = 4.0
    truth = solve(c, s, t, 2.0, 3.0)["cost"]
    p = rng.random((h, w))
    r0 = soft_guided_astar(c, s, t, 2.0, 3.0, p, lam=0.0)
    assert r0 is not None and abs(r0["cost"] - truth) < 1e-6
    for lam in (0.25, 0.5, 1.0, 2.0):
        r = soft_guided_astar(c, s, t, 2.0, 3.0, p, lam=lam)
        assert r is not None and r["cost"] >= truth - 1e-6
        # valid path on finite cells
        assert all(np.isfinite(c[x]) for x in r["path"])
    # tiebreak A* must remain optimal
    hmax = combined_potential(c, t, (3.0, 2.0), (2,))
    rt = tiebreak_astar(c, s, t, 2.0, 3.0, p, hmap=hmax)
    assert rt is not None and abs(rt["cost"] - truth) < 1e-6

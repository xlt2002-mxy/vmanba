import numpy as np

from vmlcp.bidirectional import bidirectional_dijkstra
from vmlcp.search import solve


def test_bidirectional_matches_dijkstra():
    rng = np.random.default_rng(13)
    for _ in range(80):
        h, w = int(rng.integers(4, 11)), int(rng.integers(4, 11))
        c = rng.integers(1, 40, size=(h, w)).astype(np.float64)
        c[rng.random((h, w)) < 0.18] = np.inf
        s, t = (0, 0), (h - 1, w - 1)
        c[s] = 5.0
        c[t] = 5.0
        dx, dy = float(rng.integers(1, 4)), float(rng.integers(1, 4))
        ref = solve(c, s, t, dx, dy)
        r = bidirectional_dijkstra(c, s, t, dx, dy)
        if ref is None:
            assert r is None
        else:
            assert r is not None and abs(r["cost"] - ref["cost"]) < 1e-7 * max(1.0, ref["cost"])
            assert r["path"][0] == s and r["path"][-1] == t
            assert all(np.isfinite(c[p]) for p in r["path"])


def test_bidirectional_edge_cases():
    c = np.ones((5, 5), dtype=np.float64)
    assert bidirectional_dijkstra(c, (2, 2), (2, 2), 1.0, 1.0)["cost"] == 0.0
    c[2, :] = np.inf
    assert bidirectional_dijkstra(c, (0, 0), (4, 4), 1.0, 1.0) is None
    # wall with one gap
    c[2, 2] = 1.0
    r = bidirectional_dijkstra(c, (0, 0), (4, 4), 1.0, 1.0)
    assert r is not None

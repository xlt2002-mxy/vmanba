import numpy as np
from scipy.sparse.csgraph import dijkstra as sparse_dijkstra

from vmlcp.coarse_graph import build_relaxed_graph, coarse_potential, block_ids
from vmlcp.heuristics import combined_potential, geometric_potential
from vmlcp.search import graph


def _random_map(rng, h, w, p_obs=0.18):
    c = rng.integers(1, 40, size=(h, w)).astype(np.float32)
    c[rng.random((h, w)) < p_obs] = np.inf
    c[0, 0] = 5.0
    c[h - 1, w - 1] = 5.0
    return c


def _check_potential(c, t, dx, dy, hmap):
    h, w = c.shape
    G = graph(c, dx, dy)
    dt = sparse_dijkstra(G.T.tocsr(), indices=t[0] * w + t[1], directed=True).reshape(h, w)
    fin = np.isfinite(c)
    # admissibility: h(v) <= true remaining cost (inf <= inf allowed)
    assert np.all(hmap[fin] <= dt[fin] + 1e-6 * np.maximum(1.0, dt[fin]))
    # consistency per fine edge: h(u) <= w(u,v) + h(v)
    indptr, indices, data = G.indptr, G.indices, G.data
    rows = np.repeat(np.arange(h * w), np.diff(indptr))
    cols = indices
    hv = hmap.ravel()
    lhs = hv[rows]
    rhs = data + hv[cols]
    ok = np.isfinite(lhs)
    assert np.all(lhs[ok] <= rhs[ok] + 1e-6 * np.maximum(1.0, np.abs(rhs[ok])))


def test_coarse_potential_admissible_and_consistent():
    rng = np.random.default_rng(7)
    for trial in range(25):
        h, w = int(rng.integers(5, 16)), int(rng.integers(5, 16))
        c = _random_map(rng, h, w)
        t = (h - 1, w - 1)
        dx, dy = float(rng.integers(1, 4)), float(rng.integers(1, 4))
        for b in (2, 3, 4):
            G, bid, dims = build_relaxed_graph(c, (dy, dx), b)
            hc = coarse_potential(c, t, (dy, dx), b, graph=G, bid=bid)
            _check_potential(c, t, dx, dy, hc)
            hmax = combined_potential(c, t, (dy, dx), (b,))
            _check_potential(c, t, dx, dy, hmax)


def test_coarse_multi_scale_max_consistent():
    rng = np.random.default_rng(11)
    for _ in range(10):
        h, w = 13, 15
        c = _random_map(rng, h, w)
        t = (h - 1, w - 1)
        hmax = combined_potential(c, t, (3.0, 2.0), (2, 4, 8))
        _check_potential(c, t, 2.0, 3.0, hmax)


def test_coarse_respects_diagonal_blocking():
    # Two free cells touching only at a corner must not create a fine/coarse edge.
    c = np.full((4, 4), np.inf, dtype=np.float32)
    c[0, 0] = 1.0
    c[1, 1] = 1.0
    c[3, 3] = 1.0
    G, bid, _ = build_relaxed_graph(c, (1.0, 1.0), 2)
    # (0,0) and (1,1) are diagonal across blocked orthogonal neighbours: the fine
    # graph has no edge between them, so no coarse edge may be invented.
    from vmlcp.search import solve
    assert solve(c, (0, 0), (1, 1), 1.0, 1.0) is None
    assert G[dims_idx(bid, (0, 0), (1, 1))] == 0.0
    hc = coarse_potential(c, (0, 0), (1.0, 1.0), 2)
    # relaxation gives free intra-block movement, so (1,1) may inherit 0 through
    # the shared block; the isolated cell (3,3) must stay unreachable.
    assert hc[1, 1] == 0.0 and np.isinf(hc[3, 3])


def dims_idx(bid, a, b):
    return int(bid[a[0], a[1]]), int(bid[b[0], b[1]])


def test_block_ids_odd_shape():
    bid, nr, nc = block_ids((5, 7), 2)
    assert (nr, nc) == (3, 4) and bid.max() == nr * nc - 1 and bid[4, 6] == 2 * 4 + 3

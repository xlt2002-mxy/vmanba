"""Relaxed coarse graph from cross-block minimum edge weights (V3 P0).

Block size b partitions the fine grid into b x b blocks.  The coarse graph has
one node per block.  For blocks A != B,

    W(A, B) = min { w(u, v) : (u, v) is a fine edge, block(u) = A, block(v) = B }

Only blocks connected by a legal fine edge get a coarse edge (NoData and
corner-cutting rules are inherited from the fine graph).  Movement inside a
block is free in the coarse graph.

Any fine path projects to a coarse walk whose cost is no larger than the fine
path (intra-block moves are dropped, each crossing edge is bounded below by the
corresponding minimum coarse edge), so d_coarse(block(v), block(t)) is an
admissible and consistent potential for the fine graph.

Do NOT replace this with "min-pooled cost x coarse cell distance": a fine path
may cross a block boundary after one cell, which that construction overestimates.
"""
import hashlib
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra as sparse_dijkstra

DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


def block_ids(shape, block_size):
    h, w = shape
    b = int(block_size)
    nr = (h + b - 1) // b
    nc = (w + b - 1) // b
    bid = ((np.arange(h) // b)[:, None] * nc + (np.arange(w) // b)[None, :]).astype(np.int64)
    return bid, nr, nc


def build_relaxed_graph(cost, spacing, block_size):
    """Build coarse graph (csr) and per-cell block ids.

    spacing is (dy, dx) or a 2-sequence; edge weights follow the fine graph:
    0.5*(c[u]+c[v]) * hypot(dr*dy, dc*dx), with corner-cutting forbidden.
    """
    c = np.asarray(cost)
    dy, dx = float(spacing[0]), float(spacing[1])
    b = int(block_size)
    if b < 1:
        raise ValueError("block_size must be >= 1")
    h, w = c.shape
    bid, nr, nc = block_ids((h, w), b)
    nb = nr * nc
    valid = np.isfinite(c)
    rows, cols, vals = [], [], []
    for dr, dc in DIRS:
        r0, r1 = max(0, -dr), min(h, h - dr)
        k0, k1 = max(0, -dc), min(w, w - dc)
        if r1 <= r0 or k1 <= k0:
            continue
        a = (slice(r0, r1), slice(k0, k1))
        bb = (slice(r0 + dr, r1 + dr), slice(k0 + dc, k1 + dc))
        ok = valid[a] & valid[bb]
        if dr and dc:
            ok &= valid[r0:r1, k0 + dc:k1 + dc] & valid[r0 + dr:r1 + dr, k0:k1]
        if not ok.any():
            continue
        A = bid[r0:r1, k0:k1][ok]
        B = bid[r0 + dr:r1 + dr, k0 + dc:k1 + dc][ok]
        cross = A != B
        if not cross.any():
            continue
        wgt = (c[a][ok][cross].astype(np.float64) + c[bb][ok][cross].astype(np.float64)) \
            * 0.5 * math.hypot(dr * dy, dc * dx)
        rows.append(A[cross])
        cols.append(B[cross])
        vals.append(wgt)
    if not rows:
        G = coo_matrix((nb, nb), dtype=np.float64).tocsr()
        return G, bid, (nr, nc)
    R = np.concatenate(rows)
    C = np.concatenate(cols)
    V = np.concatenate(vals)
    key = R * nb + C
    order = np.argsort(key, kind="stable")
    ks, vs = key[order], V[order]
    uniq, start = np.unique(ks, return_index=True)
    # keys are sorted, so reduceat over group starts takes the exact group minimum
    minw = np.minimum.reduceat(vs, start)
    G = coo_matrix((minw, (uniq // nb, uniq % nb)), shape=(nb, nb), dtype=np.float64).tocsr()
    return G, bid, (nr, nc)


def reverse_potential(G, goal_block):
    """Shortest coarse distance from every block to goal_block (inf if unreachable)."""
    try:
        d = sparse_dijkstra(G.T.tocsr(), indices=int(goal_block), directed=True)
    except IndexError:
        d = np.full(G.shape[0], np.inf)
    return np.asarray(d, dtype=np.float64)


def coarse_potential(cost, goal, spacing, block_size, graph=None, bid=None):
    """Admissible consistent potential on fine cells: h(v) = d_coarse(block(v), block(goal))."""
    c = np.asarray(cost)
    dy, dx = float(spacing[0]), float(spacing[1])
    if graph is None or bid is None:
        G, bid, _ = build_relaxed_graph(c, (dy, dx), block_size)
    else:
        G = graph
    tb = int(bid[goal[0], goal[1]])
    d = reverse_potential(G, tb)
    return d[bid].astype(np.float64)


class CoarseCache:
    """Cache relaxed graphs (and optionally potentials) by map content.

    Cache key covers cost bytes, shape, spacing and block size, so any change to
    the map, cost rule or scale invalidates the entry.
    """

    def __init__(self, max_entries=32):
        self.max_entries = int(max_entries)
        self.graphs = {}
        self.potentials = {}

    @staticmethod
    def _key(cost, spacing, block_size):
        c = np.ascontiguousarray(cost)
        digest = hashlib.blake2b(c.tobytes(), digest_size=16).hexdigest()
        return (c.shape, str(c.dtype), round(float(spacing[0]), 9), round(float(spacing[1]), 9),
                int(block_size), digest)

    def graph(self, cost, spacing, block_size):
        k = self._key(cost, spacing, block_size)
        hit = self.graphs.get(k)
        if hit is None:
            if len(self.graphs) >= self.max_entries:
                self.graphs.pop(next(iter(self.graphs)))
            hit = build_relaxed_graph(cost, spacing, block_size)
            self.graphs[k] = hit
        G, bid, dims = hit
        return k, G, bid, dims

    def potential(self, cost, goal, spacing, block_size):
        k, G, bid, dims = self.graph(cost, spacing, block_size)
        pk = (k, int(goal[0]), int(goal[1]))
        hit = self.potentials.get(pk)
        if hit is None:
            if len(self.potentials) >= self.max_entries:
                self.potentials.pop(next(iter(self.potentials)))
            tb = int(bid[goal[0], goal[1]])
            d = reverse_potential(G, tb)
            hit = d[bid].astype(np.float64)
            self.potentials[pk] = hit
        return hit

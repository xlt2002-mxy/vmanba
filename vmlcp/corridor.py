"""Connectivity-adaptive corridor from predicted probabilities (V3 P1).

Given a probability map and the original cost grid, cells are activated in
descending probability order (equal probabilities batched).  Start and goal are
forced active.  The first probability level tau* at which start and goal become
connected is the highest threshold for which the threshold set still contains a
valid path.  Adjacency matches the fine graph exactly (8-neighbour, diagonal
moves require both orthogonal cells finite, i.e. no corner cutting).
"""
import numpy as np
from scipy.ndimage import binary_dilation

DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


class _DSU:
    __slots__ = ("parent", "rank")

    def __init__(self, n):
        self.parent = list(range(int(n)))
        self.rank = [0] * int(n)

    def find(self, x):
        parent = self.parent
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def connectivity_threshold(p, c, s, t):
    """Return tau* in [0, 1] (or None if no valid path exists at all).

    Mask semantics: {v : p(v) >= tau*} plus start/goal.  tau* = 1.0 when the
    forced start/goal pair is already connected (e.g. adjacent or identical).
    """
    p = np.asarray(p, dtype=np.float64)
    c = np.asarray(c)
    h, w = p.shape
    valid = np.isfinite(c)
    for r, k in (s, t):
        if not (0 <= r < h and 0 <= k < w and valid[r, k]):
            return None
    si = s[0] * w + s[1]
    ti = t[0] * w + t[1]
    if si == ti:
        return 1.0
    dsu = _DSU(h * w)
    active = np.zeros(h * w, dtype=bool)
    active[si] = True
    active[ti] = True

    def union_with_active(u):
        r, k = divmod(u, w)
        for dr, dc in DIRS:
            a, b = r + dr, k + dc
            if not (0 <= a < h and 0 <= b < w):
                continue
            v = a * w + b
            if not active[v]:
                continue
            if dr and dc and not (valid[r, b] and valid[a, k]):
                continue
            dsu.union(u, v)

    union_with_active(si)
    union_with_active(ti)
    if dsu.find(si) == dsu.find(ti):
        return 1.0

    pv = p.ravel()
    order = np.argsort(-pv, kind="stable")
    vals = pv[order]
    i = 0
    n = order.size
    while i < n:
        v = vals[i]
        j = i + 1
        while j < n and vals[j] == v:
            j += 1
        batch = order[i:j]
        # activate batch simultaneously so same-level neighbours connect
        for u in batch:
            if valid.ravel()[u]:
                active[u] = True
        for u in batch:
            if valid.ravel()[u] and u != si and u != ti:
                union_with_active(u)
        if dsu.find(si) == dsu.find(ti):
            return float(v) if np.isfinite(v) else 0.0
        i = j
    # even with every valid cell active start and goal are disconnected
    return None


def corridor_mask(p, c, s, t, threshold, radius=0):
    """Mask {p >= threshold}, obstacle-aware dilation, start/goal forced."""
    p = np.asarray(p)
    c = np.asarray(c)
    finite = np.isfinite(c)
    base = (p >= threshold) & finite
    if radius and radius > 0:
        base = binary_dilation(base, iterations=int(radius), mask=finite)
    mask = base & finite
    mask[s] = finite[s]
    mask[t] = finite[t]
    return mask


def adaptive_candidate(p, c, s, t, dx, dy, solve_fn, thresholds_offsets=(0.0, 0.05, 0.10),
                       radii=(0, 2, 4, 8)):
    """Try tau* minus offsets and dilation radii; return first feasible result.

    solve_fn(mask) -> solve result or None.
    """
    tau = connectivity_threshold(p, c, s, t)
    if tau is None:
        return None, dict(tau=None, attempts=0)
    attempts = 0
    for off in thresholds_offsets:
        thr = max(0.0, tau - off)
        for rad in radii:
            attempts += 1
            mask = corridor_mask(p, c, s, t, thr, rad)
            r = solve_fn(mask)
            if r is not None:
                return r, dict(tau=tau, threshold=thr, radius=rad, attempts=attempts,
                               corridor_ratio=float(mask.mean()), mask=mask)
    return None, dict(tau=tau, attempts=attempts)

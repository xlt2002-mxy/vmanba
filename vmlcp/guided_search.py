"""Soft cost guidance and probability tie-break search (V3 P1).

Soft weights keep the hard-mask corridor optional:
    w_lambda(u, v) = w(u, v) * (1 + lambda * (1 - mean(p(u), p(v))))
The returned path is always re-priced under the ORIGINAL weights; optimality
under modified weights is not optimality under original weights.
"""
import heapq
import math

import numpy as np

DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


def _min_finite(c):
    f = c[np.isfinite(c)]
    return float(f.min()) if f.size else 0.0


def _path_original_cost(c, path, dx, dy):
    total = 0.0
    for (r0, k0), (r1, k1) in zip(path[:-1], path[1:]):
        dr, dc = r1 - r0, k1 - k0
        total += 0.5 * (float(c[r0, k0]) + float(c[r1, k1])) * math.hypot(dr * dy, dc * dx)
    return total


def _reconstruct(parent, si, ti, w):
    path = [ti]
    while path[-1] != si:
        path.append(parent[path[-1]])
    return [divmod(j, w) for j in path[::-1]]


def soft_guided_astar(c, s, t, dx, dy, p, lam, mask=None, hmap=None):
    """A* on soft-reweighted graph; potential must be consistent for base weights.

    Reweighted edges are >= base edges, so any admissible/consistent potential
    for the original graph (e.g. combined_potential) stays consistent here.
    """
    c = np.asarray(c)
    p = np.asarray(p, dtype=np.float64)
    h, w = c.shape
    if not (0 <= s[0] < h and 0 <= s[1] < w and 0 <= t[0] < h and 0 <= t[1] < w):
        return None
    if not (np.isfinite(c[s]) and np.isfinite(c[t])):
        return None
    if mask is not None and not (mask[s] and mask[t]):
        return None
    si, ti = s[0] * w + s[1], t[0] * w + t[1]
    if si == ti:
        return dict(path=[s], cost=0.0, modified_cost=0.0, expanded=0)
    if hmap is None:
        mc = _min_finite(c)
        tr, tk = t

        def hfun(r, k):
            return mc * math.hypot((r - tr) * dy, (k - tk) * dx)
    else:
        def hfun(r, k):
            hv = float(hmap[r, k])
            return hv if np.isfinite(hv) else math.inf

    hs0 = hfun(*s)
    if not np.isfinite(hs0):
        return None
    dist = {si: 0.0}
    parent = {}
    q = [(hs0, 0.0, si)]
    expanded = 0
    lam = float(lam)
    while q:
        f, d, i = heapq.heappop(q)
        if d != dist.get(i):
            continue
        expanded += 1
        if i == ti:
            path = _reconstruct(parent, si, ti, w)
            return dict(path=path, cost=_path_original_cost(c, path, dx, dy),
                        modified_cost=d, expanded=expanded)
        r, k = divmod(i, w)
        base = float(c[r, k])
        pr = float(p[r, k])
        for dr, dc in DIRS:
            a, b = r + dr, k + dc
            if not (0 <= a < h and 0 <= b < w and np.isfinite(c[a, b])):
                continue
            if mask is not None and not mask[a, b]:
                continue
            if dr and dc and not (np.isfinite(c[r, b]) and np.isfinite(c[a, k])):
                continue
            edge = 0.5 * (base + float(c[a, b])) * math.hypot(dr * dy, dc * dx)
            pbar = 0.5 * (pr + float(p[a, b]))
            mod = edge * (1.0 + lam * (1.0 - pbar))
            j = a * w + b
            nd = d + mod
            if nd < dist.get(j, math.inf) - 1e-15:
                hv = hfun(a, b)
                if not np.isfinite(hv):
                    continue
                dist[j] = nd
                parent[j] = i
                heapq.heappush(q, (nd + hv, nd, j))
    return None


def tiebreak_astar(c, s, t, dx, dy, p, hmap=None):
    """A* on original weights; probability only breaks ties in equal primary f.

    Preserves original-cost optimality for any consistent potential.
    """
    c = np.asarray(c)
    p = np.asarray(p, dtype=np.float64)
    h, w = c.shape
    if not (np.isfinite(c[s]) and np.isfinite(c[t])):
        return None
    si, ti = s[0] * w + s[1], t[0] * w + t[1]
    if si == ti:
        return dict(path=[s], cost=0.0, expanded=0)
    if hmap is None:
        mc = _min_finite(c)
        hmap = mc * np.hypot((np.arange(h)[:, None] - t[0]) * dy,
                             (np.arange(w)[None, :] - t[1]) * dx)
    hs = float(hmap[s])
    if not np.isfinite(hs):
        return None
    dist = {si: 0.0}
    parent = {}
    q = [(hs, -float(p[s]), 0.0, si)]
    expanded = 0
    while q:
        f, negp, d, i = heapq.heappop(q)
        if d != dist.get(i):
            continue
        expanded += 1
        if i == ti:
            path = _reconstruct(parent, si, ti, w)
            return dict(path=path, cost=_path_original_cost(c, path, dx, dy), expanded=expanded)
        r, k = divmod(i, w)
        base = float(c[r, k])
        for dr, dc in DIRS:
            a, b = r + dr, k + dc
            if not (0 <= a < h and 0 <= b < w and np.isfinite(c[a, b])):
                continue
            if dr and dc and not (np.isfinite(c[r, b]) and np.isfinite(c[a, k])):
                continue
            hv = float(hmap[a, b])
            if not np.isfinite(hv):
                continue
            edge = 0.5 * (base + float(c[a, b])) * math.hypot(dr * dy, dc * dx)
            j = a * w + b
            nd = d + edge
            if nd < dist.get(j, math.inf) - 1e-15:
                dist[j] = nd
                parent[j] = i
                heapq.heappush(q, (nd + hv, -float(p[a, b]), nd, j))
    return None

"""Single-pass bounded-suboptimal searches using an admissible coarse potential.

Two variants:
  * weighted_astar: f(v) = g(v) + w * h(v), w = 1 + eps. For admissible and
    consistent h, the returned path costs at most w * C* (classic WA* bound).
  * focal_search: two-list bounded search. f_min is the minimum f on OPEN;
    the focal list keeps OPEN nodes with f <= (1+eps) * f_min and is ordered
    by the learned corridor probability p (high p first). Taking the goal from
    the focal list guarantees cost <= (1+eps) * C*. Unlike verify_v3 it needs
    only one search pass (no separate candidate + verification).

Both require an admissible, consistent heuristic array `hmap` (e.g. the b2
coarse potential) and positive fine-grid edge costs matching vmlcp.search.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


def _reconstruct(parent, si, ti, w):
    path = [ti]
    while path[-1] != si:
        path.append(parent[path[-1]])
    return [divmod(j, w) for j in path[::-1]]


def _valid_endpoints(c, s, t):
    h, w = c.shape
    return (0 <= s[0] < h and 0 <= s[1] < w and 0 <= t[0] < h and 0 <= t[1] < w
            and np.isfinite(c[s]) and np.isfinite(c[t]))


def weighted_astar(c, s, t, dx, dy, hmap, w=1.0):
    """Weighted A* on original edge weights with admissible potential hmap.

    w >= 1. Returns dict(path, cost, expanded, weight, bound_type) or None.
    For admissible consistent hmap the solution cost is <= w * C*.
    """
    c = np.asarray(c)
    hmap = np.asarray(hmap, dtype=np.float64)
    h, wd = c.shape
    if not _valid_endpoints(c, s, t):
        return None
    wgt = float(w)
    if wgt < 1.0:
        raise ValueError("weight must be >= 1")
    si, ti = s[0] * wd + s[1], t[0] * wd + t[1]
    if si == ti:
        return dict(path=[s], cost=0.0, expanded=0, weight=wgt,
                    bound_type="weighted_theorem", certified_exact=True,
                    certified_bounded=True)
    h0 = float(hmap[s])
    if not np.isfinite(h0):
        return None
    dist = {si: 0.0}
    parent = {}
    q = [(wgt * h0, 0.0, si)]
    expanded = 0
    push, pop = heapq.heappush, heapq.heappop
    INF = math.inf
    while q:
        _, d, i = pop(q)
        if d != dist.get(i):
            continue
        expanded += 1
        if i == ti:
            return dict(path=_reconstruct(parent, si, ti, wd), cost=float(d),
                        expanded=expanded, weight=wgt,
                        bound_type="weighted_theorem", certified_exact=False,
                        certified_bounded=True)
        r, k = divmod(i, wd)
        base = float(c[r, k])
        for dr, dc in DIRS:
            a, b = r + dr, k + dc
            if a < 0 or a >= h or b < 0 or b >= wd or not np.isfinite(c[a, b]):
                continue
            if dr and dc and not (np.isfinite(c[r, b]) and np.isfinite(c[a, k])):
                continue
            hv = float(hmap[a, b])
            if not np.isfinite(hv):
                continue
            edge = 0.5 * (base + float(c[a, b])) * math.hypot(dr * dy, dc * dx)
            nd = d + edge
            j = a * wd + b
            if nd < dist.get(j, INF) - 1e-15:
                dist[j] = nd
                parent[j] = i
                push(q, (nd + wgt * hv, nd, j))
    return None


def focal_search(c, s, t, dx, dy, p, hmap, eps=0.02, guide="p", lam=0.5):
    """Model-guided focal search with a (1+eps) suboptimality guarantee.

    guide:
      "p"  : high corridor probability first (uses the model strongly),
      "f"  : lowest f first inside focal (model only breaks ties),
      "h"  : lowest admissible h first (goal-directed inside focal),
      "hp" : scaled h reduced by corridor probability, h*(1-beta*p),
      "g"  : deepest g first (depth-first-like inside focal),
      "soft": priority g_soft + h, where g_soft accumulates edges reweighted by
              (1 + lam*(1-p)) (mimics soft-guided A* ordering).
    Returns dict(path, cost, expanded, lower_bound, gap_bound_pct,
    certified_bounded, certified_exact, eps, guide) or None.
    """
    c = np.asarray(c)
    p = np.asarray(p, dtype=np.float64)
    hmap = np.asarray(hmap, dtype=np.float64)
    if p.shape != c.shape or hmap.shape != c.shape:
        raise ValueError("p and hmap must match cost shape")
    h, wd = c.shape
    if not _valid_endpoints(c, s, t):
        return None
    eps = max(0.0, float(eps))
    si, ti = s[0] * wd + s[1], t[0] * wd + t[1]
    if si == ti:
        return dict(path=[s], cost=0.0, expanded=0, lower_bound=0.0,
                    gap_bound_pct=0.0, certified_exact=True, certified_bounded=True,
                    eps=eps, guide=guide)
    h0 = float(hmap[s])
    if not np.isfinite(h0):
        return None

    p_flat = p.ravel()
    h_flat = hmap.ravel()
    g = {si: 0.0}
    gs = {si: 0.0}   # reweighted (soft) path cost used only for ordering
    parent = {}
    open_flag = {si: True}
    open_f = []       # (f, d, j)
    focal = []        # (priority_tuple, counter, d, j)
    outside = []      # (f, d, j)
    counter = 0
    push, pop = heapq.heappush, heapq.heappop
    INF = math.inf
    tol = 1e-12
    hp_beta = 0.5

    def prio(j, f, d):
        pj = float(p_flat[j])
        hv = float(h_flat[j])
        if guide == "f":
            return (f, -pj, d)
        if guide == "h":
            return (hv, f, -pj, d)
        if guide == "hp":
            return (hv * (1.0 - hp_beta * pj), f, -pj, d)
        if guide == "g":
            return (-d, hv, f)
        if guide == "soft":
            return (float(gs.get(j, INF)) + hv, f, -pj, d)
        return (-pj, f, d)

    counter += 1
    push(open_f, (h0, 0.0, si))
    push(focal, (prio(si, h0, 0.0), counter, 0.0, si))
    expanded = 0
    f_min = h0

    while True:
        # 1) current min f over OPEN
        while open_f:
            f, d, j = open_f[0]
            if not open_flag.get(j) or d != g.get(j):
                pop(open_f)
                continue
            break
        if not open_f:
            return None
        f_min = open_f[0][0]
        thr = (1.0 + eps) * f_min + 1e-9

        # 2) grow focal set as the threshold rises
        while outside:
            f, d, j = outside[0]
            if not open_flag.get(j) or d != g.get(j):
                pop(outside)
                continue
            if f <= thr:
                pop(outside)
                counter += 1
                push(focal, (prio(j, f, d), counter, d, j))
            else:
                break

        # 3) select next valid open node from focal (fallback to min-f if empty)
        chosen = None
        while focal:
            entry = focal[0]
            d, j = entry[-2], entry[-1]
            if not open_flag.get(j) or d != g.get(j):
                pop(focal)
                continue
            f = d + float(h_flat[j])
            if f > thr:
                # threshold only grows, so this should not happen; re-queue safely
                pop(focal)
                push(outside, (f, d, j))
                continue
            chosen = entry
            pop(focal)
            break
        if chosen is None:
            # Should not happen because min-f open node has f=f_min<=thr;
            # fall back to the min-f node from open_f.
            f, d, j = open_f[0]
            chosen = (None, 0, d, j)

        _, _, d, i = chosen
        if d != g.get(i) or not open_flag.get(i):
            continue
        open_flag[i] = False
        if i == ti:
            cost = float(d)
            lower = float(f_min)
            gap = 100.0 * max(0.0, cost / max(lower, 1e-15) - 1.0) if lower > 0 else 0.0
            exact = bool(eps <= 0 or cost <= lower + 10 * tol * max(1.0, abs(cost)))
            return dict(path=_reconstruct(parent, si, ti, wd), cost=cost,
                        expanded=expanded + 1, lower_bound=lower,
                        gap_bound_pct=float(gap), certified_exact=exact,
                        certified_bounded=True, eps=eps, guide=guide,
                        bound_type="focal")
        expanded += 1
        r, k = divmod(i, wd)
        base = float(c[r, k])
        for dr, dc in DIRS:
            a, b = r + dr, k + dc
            if a < 0 or a >= h or b < 0 or b >= wd or not np.isfinite(c[a, b]):
                continue
            if dr and dc and not (np.isfinite(c[r, b]) and np.isfinite(c[a, k])):
                continue
            hv = float(hmap[a, b])
            if not np.isfinite(hv):
                continue
            edge = 0.5 * (base + float(c[a, b])) * math.hypot(dr * dy, dc * dx)
            nd = d + edge
            j = a * wd + b
            if nd < g.get(j, INF) - 1e-15:
                g[j] = nd
                parent[j] = i
                pbar = 0.5 * (float(p_flat[i]) + float(p_flat[j]))
                gs[j] = float(gs[i]) + edge * (1.0 + float(lam) * (1.0 - pbar))
                open_flag[j] = True
                counter += 1
                push(open_f, (nd + hv, nd, j))
                if nd + hv <= thr:
                    counter += 1
                    push(focal, (prio(j, nd + hv, nd), counter, nd, j))
                else:
                    push(outside, (nd + hv, nd, j))

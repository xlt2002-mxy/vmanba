"""Global verification with admissible/consistent potential (V3 P0).

verify_v3 returns a feasible incumbent plus either
  * certified_exact (eps == 0): proven optimal on the discrete fine graph, or
  * certified_bounded (eps > 0):  U <= (1 + eps) * L  with L a valid lower bound.

The legacy vmlcp.search.verify is kept untouched for backward comparison.
"""
import heapq
import math

import numpy as np

from .heuristics import geometric_potential
from .search import neighbors


def _check_endpoints(c, s, t):
    h, w = c.shape
    for r, k in (s, t):
        if not (0 <= r < h and 0 <= k < w and np.isfinite(c[r, k])):
            return False
    return True


def _reconstruct(parent, si, ti, w):
    path = [ti]
    while path[-1] != si:
        path.append(parent[path[-1]])
    return [divmod(j, w) for j in path[::-1]]


def astar_with_potential(c, s, t, dx, dy, hmap, mask=None):
    """Optimal A* on the fine graph using a consistent potential hmap.

    Returns dict(path, cost, expanded) or None if unreachable.
    """
    c = np.asarray(c)
    h, w = c.shape
    if not _check_endpoints(c, s, t):
        return None
    if mask is not None and not (mask[s] and mask[t]):
        return None
    si = s[0] * w + s[1]
    ti = t[0] * w + t[1]
    if si == ti:
        return dict(path=[s], cost=0.0, expanded=0)
    hs = float(hmap[s])
    if not np.isfinite(hs):
        return None
    dist = {si: 0.0}
    parent = {}
    q = [(hs, 0.0, si)]
    expanded = 0
    while q:
        f, d, i = heapq.heappop(q)
        if d != dist.get(i):
            continue
        if i == ti:
            return dict(path=_reconstruct(parent, si, ti, w), cost=d, expanded=expanded)
        expanded += 1
        r, k = divmod(i, w)
        for a, b, edge in neighbors(c, r, k, dx, dy):
            if mask is not None and not mask[a, b]:
                continue
            j = a * w + b
            hv = float(hmap[a, b])
            if not np.isfinite(hv):
                continue
            nd = d + edge
            nf = nd + hv
            old = dist.get(j)
            if old is None or nd < old - 1e-15:
                dist[j] = nd
                parent[j] = i
                heapq.heappush(q, (nf, nd, j))
    return None


def verify_v3(c, s, t, dx, dy, upper, eps=0.0, hmap=None):
    """Certified verification against a feasible upper bound.

    Parameters
    ----------
    upper : cost of a feasible incumbent path (the candidate).
    eps   : allowed relative error; eps=0 demands discrete optimality.
    hmap  : admissible consistent potential array (fine-grid). Defaults to the
            geometric potential. Caller may pass combined_potential(...).

    Returns dict with path/cost of a strictly better path if one was found,
    lower_bound, certified_exact, certified_bounded, gap_bound_pct, expanded
    and termination. If path is None, the caller keeps its incumbent.
    """
    c = np.asarray(c)
    h, w = c.shape
    upper = float(upper)
    eps = float(eps)
    base = dict(path=None, cost=None, upper_bound=upper, lower_bound=0.0,
                certified_exact=False, certified_bounded=False, gap_bound_pct=None,
                expanded=0, eps=eps)
    if not _check_endpoints(c, s, t):
        base.update(termination="invalid_endpoint")
        return base
    if not np.isfinite(upper) or upper < 0:
        base.update(termination="invalid_upper_bound")
        return base
    if hmap is None:
        hmap = geometric_potential(c, t, (dy, dx))
    si = s[0] * w + s[1]
    ti = t[0] * w + t[1]
    if si == ti:
        base.update(path=[s], cost=0.0, upper_bound=0.0, lower_bound=0.0,
                    certified_exact=True, certified_bounded=True, gap_bound_pct=0.0,
                    termination="start_is_goal")
        return base
    hs = float(hmap[s])
    if not np.isfinite(hs):
        # Relaxation says the goal is unreachable; conservative refusal to certify.
        base.update(termination="admissible_potential_infinite")
        return base
    tol = 1e-12 * max(1.0, abs(upper))
    bound = upper / (1.0 + eps) if eps > 0 else upper
    prune = bound - tol
    dist = {si: 0.0}
    parent = {}
    q = [(hs, 0.0, si)]
    expanded = 0
    while q:
        f, d, i = heapq.heappop(q)
        if d != dist.get(i):
            continue
        if f >= prune:
            # all remaining open states have f >= prune (heap is ordered by f)
            heapq.heappush(q, (f, d, i))
            break
        expanded += 1
        if i == ti:
            # consistent potential => first popped goal is optimal
            base.update(path=_reconstruct(parent, si, ti, w), cost=float(d),
                        lower_bound=float(d), upper_bound=float(d),
                        certified_exact=True, certified_bounded=True,
                        gap_bound_pct=0.0, expanded=expanded,
                        termination="optimal_path_found")
            return base
        r, k = divmod(i, w)
        for a, b, edge in neighbors(c, r, k, dx, dy):
            hv = float(hmap[a, b])
            if not np.isfinite(hv):
                continue
            j = a * w + b
            nd = d + edge
            nf = nd + hv
            if nf >= prune:
                continue
            old = dist.get(j)
            if old is None or nd < old - 1e-15:
                dist[j] = nd
                parent[j] = i
                heapq.heappush(q, (nf, nd, j))
    # Queue exhausted (or min f reached the pruning threshold): no path cheaper
    # than prune exists, because any path cheaper than prune would keep all its
    # open prefixes at f <= path cost < prune and would have been expanded.
    lower = min(upper, prune)
    lower = max(0.0, lower)
    gap = 100.0 * max(0.0, upper / lower - 1.0) if lower > 0 else (0.0 if upper == 0 else None)
    if eps <= 0:
        exact = (upper <= lower + 10 * tol)
        base.update(lower_bound=float(lower), certified_exact=bool(exact),
                    certified_bounded=bool(exact), gap_bound_pct=0.0 if exact else gap,
                    expanded=expanded,
                    termination="incumbent_optimal" if exact else "search_incomplete")
        return base
    certified_bounded = upper <= (1.0 + eps) * lower + 10 * tol
    base.update(lower_bound=float(lower), certified_exact=False,
                certified_bounded=bool(certified_bounded), gap_bound_pct=float(gap),
                expanded=expanded,
                termination="bounded_certificate" if certified_bounded else "search_incomplete")
    return base

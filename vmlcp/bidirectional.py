"""Bidirectional Dijkstra baseline (V3 B3).

The fine cost graph is undirected in weight (w(u,v) = w(v,u) = 0.5*(c_u+c_v)*len),
so the reverse search uses the same neighbour relation.  Terminates when the
sum of the two frontier minima reaches the best meeting upper bound mu.
"""
import heapq
import math

import numpy as np

from .search import neighbors


def bidirectional_dijkstra(c, s, t, dx, dy):
    c = np.asarray(c)
    h, w = c.shape
    for r, k in (s, t):
        if not (0 <= r < h and 0 <= k < w and np.isfinite(c[r, k])):
            return None
    if s == t:
        return dict(path=[s], cost=0.0, expanded=0)
    si, ti = s[0] * w + s[1], t[0] * w + t[1]
    df = {si: 0.0}
    db = {ti: 0.0}
    pf = {si: None}
    pb = {ti: None}
    qf = [(0.0, si)]
    qb = [(0.0, ti)]
    mu = math.inf
    meet = None
    ef = eb = 0
    while qf and qb:
        while qf and qf[0][0] != df.get(qf[0][1]):
            heapq.heappop(qf)
        while qb and qb[0][0] != db.get(qb[0][1]):
            heapq.heappop(qb)
        if not qf or not qb:
            break
        if qf[0][0] + qb[0][0] >= mu:
            break
        # expand the smaller frontier
        if qf[0][0] <= qb[0][0]:
            d, i = heapq.heappop(qf)
            if d != df.get(i):
                continue
            ef += 1
            r, k = divmod(i, w)
            for a, b, edge in neighbors(c, r, k, dx, dy):
                j = a * w + b
                nd = d + edge
                if nd < df.get(j, math.inf):
                    df[j] = nd
                    pf[j] = i
                    heapq.heappush(qf, (nd, j))
                    if j in db and nd + db[j] < mu:
                        mu = nd + db[j]
                        meet = j
        else:
            d, i = heapq.heappop(qb)
            if d != db.get(i):
                continue
            eb += 1
            r, k = divmod(i, w)
            for a, b, edge in neighbors(c, r, k, dx, dy):
                j = a * w + b
                nd = d + edge
                if nd < db.get(j, math.inf):
                    db[j] = nd
                    pb[j] = i
                    heapq.heappush(qb, (nd, j))
                    if j in df and df[j] + nd < mu:
                        mu = df[j] + nd
                        meet = j
    if meet is None or not np.isfinite(mu):
        return None
    # reconstruct: s -> ... -> meet using pf, meet -> ... -> t using pb
    left = []
    u = meet
    while u is not None:
        left.append(u)
        u = pf.get(u)
    left.reverse()
    right = []
    u = pb.get(meet)
    while u is not None:
        right.append(u)
        u = pb.get(u)
    path = [divmod(i, w) for i in left + right]
    return dict(path=path, cost=float(mu), expanded=ef + eb)

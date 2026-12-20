"""Admissible, consistent heuristics for the fine cost graph (V3 P0).

* geometric: min_finite_cost * Euclidean distance to goal (admissible because
  every fine edge costs >= min_cost * edge length).
* coarse: reverse shortest distance on the cross-block min-edge relaxation.

Each component is consistent with respect to original fine edges; the pointwise
maximum of consistent heuristics is consistent, so combinations are valid for
A* / verification.
"""
import math

import numpy as np

from .coarse_graph import coarse_potential
from .search import _min_finite


def geometric_potential(cost, goal, spacing):
    c = np.asarray(cost)
    dy, dx = float(spacing[0]), float(spacing[1])
    h, w = c.shape
    mc = _min_finite(c)
    rr = (np.arange(h) - goal[0]) * dy
    cc = (np.arange(w) - goal[1]) * dx
    return mc * np.hypot(rr[:, None], cc[None, :]).astype(np.float64)


def fine_min_cost(cost):
    return _min_finite(cost)


def combined_potential(cost, goal, spacing, block_sizes=(2,), cache=None, graphs=None):
    """max(geometric, coarse potentials for each block size).

    graphs: optional dict block_size -> (G, bid) already built for this map.
    cache: optional CoarseCache (enables reuse by map content).
    """
    h = geometric_potential(cost, goal, spacing)
    for b in block_sizes:
        if cache is not None:
            hc = cache.potential(cost, goal, spacing, b)
        else:
            g = graphs.get(b) if graphs is not None else None
            hc = coarse_potential(cost, goal, spacing, b,
                                  graph=g[0] if g else None, bid=g[1] if g else None)
        h = np.maximum(h, hc)
    return h

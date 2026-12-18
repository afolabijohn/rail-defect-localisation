"""Map matching: work out which track the train was on, and where.

Two methods are compared:

nearest_edge_match
    Snap each GPS fix to the closest track on its own. Simple, but on
    multi-track railways it flips between parallel lines whenever the
    noise pushes a fix closer to the wrong one.

hmm_match
    A Hidden Markov Model in the style of Newson and Krumm (2009). Each
    nearby track position is a hidden state. Emission scores say how
    likely the GPS fix is given that state (closer is better). Transition
    scores say how plausible it is to move between two states in one
    step, by comparing distance along the network with straight-line
    distance between the fixes. A train cannot jump between parallel
    tracks without a crossover, so topology does the heavy lifting.
    The Viterbi algorithm then finds the single most likely sequence.
"""
from __future__ import annotations

import math
from functools import lru_cache

import networkx as nx
import numpy as np
import pandas as pd

from .network import EdgeIndex


def nearest_edge_match(df: pd.DataFrame, index: EdgeIndex, radius: float = 60.0) -> pd.DataFrame:
    out = df.copy()
    mx, my, edges = [], [], []
    for x, y in zip(df.gps_x, df.gps_y):
        cands = [] if np.isnan(x) else index.candidates(x, y, radius)
        if cands:
            e, _, p, _ = cands[0]
            mx.append(p.x); my.append(p.y); edges.append(e)
        else:
            mx.append(np.nan); my.append(np.nan); edges.append(None)
    out["match_x"], out["match_y"], out["match_edge"] = mx, my, edges
    return out


def hmm_match(
    df: pd.DataFrame,
    index: EdgeIndex,
    radius: float = 60.0,
    sigma_z: float = 8.0,
    beta: float = 5.0,
    max_candidates: int = 8,
    huber_k: float = 1.5,
) -> pd.DataFrame:
    """Viterbi map matching. sigma_z is the assumed GPS noise in metres;
    beta controls how strongly detours along the network are penalised.
    huber_k sets where the emission score switches from quadratic to linear
    (in units of sigma_z), which makes the matcher robust to outliers."""
    g = index.g
    sp = _shortest_paths(g)

    def route_distance(a, b) -> float:
        (ea, off_a, _, _), (eb, off_b, _, _) = a, b
        if set(ea) == set(eb):
            return abs(_offset_from(g, eb, off_b, ea[0]) - _offset_from(g, ea, off_a, ea[0]))
        best = math.inf
        for na, da in _ends(g, ea, off_a):
            for nb, db in _ends(g, eb, off_b):
                d = sp(na).get(nb, math.inf)
                best = min(best, da + d + db)
        return best

    rows = [i for i, x in enumerate(df.gps_x) if not np.isnan(x)]
    pts = df[["gps_x", "gps_y"]].to_numpy()
    cand = {i: index.candidates(*pts[i], radius)[:max_candidates] for i in rows}

    def emission(c):
        # Huber-style score: Gaussian for normal noise, linear in the tails,
        # so a single multipath outlier cannot outvote many good fixes.
        z = c[3] / sigma_z
        return -0.5 * z * z if z <= huber_k else -huber_k * z + 0.5 * huber_k ** 2

    chosen: dict[int, tuple] = {}
    segment: list[int] = []
    scores: list[np.ndarray] = []
    back: list[np.ndarray] = []

    def flush():
        if not segment:
            return
        k = int(np.argmax(scores[-1]))
        for j in range(len(segment) - 1, -1, -1):
            chosen[segment[j]] = cand[segment[j]][k]
            if j > 0:
                k = int(back[j][k])
        segment.clear(); scores.clear(); back.clear()

    prev = None
    for i in rows:
        cs = cand[i]
        if not cs:
            flush(); prev = None
            continue
        em = np.array([emission(c) for c in cs])
        if prev is None:
            segment.append(i); scores.append(em); back.append(np.zeros(len(cs), int))
            prev = i
            continue
        gc = float(np.hypot(*(pts[i] - pts[prev])))
        pcs = cand[prev]
        trans = np.full((len(pcs), len(cs)), -np.inf)
        for a, ca in enumerate(pcs):
            for b, cb in enumerate(cs):
                rd = route_distance(ca, cb)
                if math.isfinite(rd):
                    trans[a, b] = -abs(rd - gc) / beta
        total = scores[-1][:, None] + trans
        best_prev = np.argmax(total, axis=0)
        best = total[best_prev, np.arange(len(cs))] + em
        if not np.isfinite(best).any():  # no connected way forward: start a new segment
            flush()
            segment.append(i); scores.append(em); back.append(np.zeros(len(cs), int))
        else:
            segment.append(i); scores.append(best); back.append(best_prev)
        prev = i
    flush()

    out = df.copy()
    out["match_x"] = [chosen[i][2].x if i in chosen else np.nan for i in range(len(df))]
    out["match_y"] = [chosen[i][2].y if i in chosen else np.nan for i in range(len(df))]
    out["match_edge"] = [chosen[i][0] if i in chosen else None for i in range(len(df))]
    return out


def _offset_from(g: nx.Graph, edge, off: float, node) -> float:
    """Distance along an edge measured from a given end node."""
    start = g.edges[edge]["start"]
    return off if start == node else g.edges[edge]["length"] - off


def _ends(g: nx.Graph, edge, off: float):
    """Both end nodes of an edge with the distance to each from the point."""
    start = g.edges[edge]["start"]
    other = edge[1] if edge[0] == start else edge[0]
    return [(start, off), (other, g.edges[edge]["length"] - off)]


def _shortest_paths(g: nx.Graph, cutoff: float = 5000.0):
    @lru_cache(maxsize=None)
    def from_node(n):
        return nx.single_source_dijkstra_path_length(g, n, cutoff=cutoff, weight="length")
    return from_node

"""Simulate an inspection train run with noisy GPS and detected defects.

The train follows a real path through the network graph. We record its
true position once per second, then corrupt it the way GPS behaves near
railways: steady Gaussian noise, occasional multipath outliers (signals
bouncing off cuttings, bridges and buildings), and short dropouts.
A handful of positions are flagged as defect detections, standing in
for the moments an ultrasonic or visual inspection system raises an alert.
"""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString
from shapely.ops import linemerge

DEFECT_TYPES = ["squat", "head check", "transverse crack", "weld defect"]


@dataclass
class RunConfig:
    speed_mps: float = 20.0        # about 45 mph
    gps_sigma_m: float = 8.0       # typical consumer GNSS error
    outlier_rate: float = 0.04     # share of fixes hit by multipath
    outlier_sigma_m: float = 35.0
    dropout_rate: float = 0.03     # share of seconds with no fix
    n_defects: int = 10
    seed: int = 7


def route_geometry(g: nx.Graph, path: list) -> LineString:
    """Join edge geometries along a node path, oriented in travel order."""
    parts = []
    for u, v in zip(path[:-1], path[1:]):
        geom = g.edges[u, v]["geometry"]
        if g.edges[u, v]["start"] != u:
            geom = LineString(list(geom.coords)[::-1])
        parts.append(geom)
    merged = linemerge(parts)
    if merged.geom_type != "LineString":  # fall back to simple concatenation
        coords = [c for p in parts for c in p.coords]
        merged = LineString(coords)
    return merged


def pick_long_route(g: nx.Graph, rng: np.random.Generator, min_length_m: float = 3000) -> list:
    """Choose a reasonably long path between two nodes."""
    nodes = list(g.nodes())
    best = None
    for _ in range(200):
        a, b = rng.choice(len(nodes), 2, replace=False)
        try:
            path = nx.shortest_path(g, nodes[a], nodes[b], weight="length")
        except nx.NetworkXNoPath:
            continue
        length = sum(g.edges[u, v]["length"] for u, v in zip(path[:-1], path[1:]))
        if best is None or length > best[1]:
            best = (path, length)
        if length >= min_length_m:
            return path
    return best[0]


def simulate_run(g: nx.Graph, cfg: RunConfig = RunConfig(), path: list | None = None) -> tuple[pd.DataFrame, LineString]:
    rng = np.random.default_rng(cfg.seed)
    path = path or pick_long_route(g, rng)
    route = route_geometry(g, path)

    chainage = np.arange(0, route.length, cfg.speed_mps)
    true_pts = [route.interpolate(c) for c in chainage]
    tx = np.array([p.x for p in true_pts])
    ty = np.array([p.y for p in true_pts])

    n = len(chainage)
    sigma = np.full(n, cfg.gps_sigma_m)
    outlier = rng.random(n) < cfg.outlier_rate
    sigma[outlier] = cfg.outlier_sigma_m
    gx = tx + rng.normal(0, sigma)
    gy = ty + rng.normal(0, sigma)
    dropout = rng.random(n) < cfg.dropout_rate
    gx[dropout] = np.nan
    gy[dropout] = np.nan

    df = pd.DataFrame({
        "t": np.arange(n), "true_chainage_m": chainage,
        "true_x": tx, "true_y": ty, "gps_x": gx, "gps_y": gy,
        "is_outlier": outlier, "defect": "",
    })
    usable = df.index[~dropout & (df.index > 5) & (df.index < n - 5)]
    idx = rng.choice(usable, size=min(cfg.n_defects, len(usable)), replace=False)
    df.loc[idx, "defect"] = rng.choice(DEFECT_TYPES, size=len(idx))
    return df, route

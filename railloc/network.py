"""Build a topology-aware railway network graph.

Two sources are supported:
  * OpenStreetMap, via osmnx (real track geometry for any UK place)
  * a small synthetic network, used for tests and offline demos

Either way the result is an undirected NetworkX graph in a metric
coordinate system (British National Grid, EPSG:27700), where every edge
carries a Shapely LineString in its "geometry" attribute and its length
in metres in "length". Trains can run in both directions, so direction
is not modelled.
"""
from __future__ import annotations

import networkx as nx
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree

BNG = "EPSG:27700"  # British National Grid, units are metres
RAIL_FILTER = '["railway"~"rail"]["service"!~"yard|siding|spur"]'


def load_osm_network(place: str, crs: str = BNG) -> nx.Graph:
    """Download running lines for a place from OpenStreetMap."""
    import osmnx as ox

    g = ox.graph_from_place(place, custom_filter=RAIL_FILTER, simplify=True, retain_all=False)
    g = ox.project_graph(g, to_crs=crs)
    return _to_undirected(g)


def _to_undirected(g_multi) -> nx.Graph:
    """Collapse an osmnx MultiDiGraph to a simple undirected graph.

    Parallel edges between the same two nodes keep the shortest one.
    Edges without a stored geometry get a straight line between nodes.
    """
    g = nx.Graph()
    for n, d in g_multi.nodes(data=True):
        g.add_node(n, x=float(d["x"]), y=float(d["y"]))
    for u, v, d in g_multi.edges(data=True):
        if u == v:
            continue
        geom = d.get("geometry")
        if geom is None:
            geom = LineString([(g.nodes[u]["x"], g.nodes[u]["y"]), (g.nodes[v]["x"], g.nodes[v]["y"])])
        geom = _orient(geom, g.nodes[u])
        if g.has_edge(u, v) and g.edges[u, v]["length"] <= geom.length:
            continue
        g.add_edge(u, v, geometry=geom, length=geom.length, start=u)
    largest = max(nx.connected_components(g), key=len)
    return g.subgraph(largest).copy()


def _orient(geom: LineString, start_node: dict) -> LineString:
    """Make sure a geometry starts at the given node."""
    sx, sy = start_node["x"], start_node["y"]
    first, last = Point(geom.coords[0]), Point(geom.coords[-1])
    p = Point(sx, sy)
    return geom if first.distance(p) <= last.distance(p) else LineString(list(geom.coords)[::-1])


def synthetic_network() -> nx.Graph:
    """A small network with two parallel tracks 4.5 m apart, joined by
    crossovers, plus a branch line. Parallel tracks are exactly where
    naive nearest-track snapping goes wrong, so it is a useful test bed.
    """
    pts = {
        # up line (y = 0) and down line (y = 4.5) running east for 6 km
        "U0": (0, 0), "U1": (2000, 0), "U2": (4000, 0), "U3": (6000, 0),
        "D0": (0, 4.5), "D1": (2000, 4.5), "D2": (4000, 4.5), "D3": (6000, 4.5),
        # branch curving away north east from U2
        "B1": (5000, 600), "B2": (5800, 1800),
    }
    g = nx.Graph()
    for n, (x, y) in pts.items():
        g.add_node(n, x=float(x), y=float(y))

    def link(u, v, via=None):
        coords = [pts[u]] + (via or []) + [pts[v]]
        geom = LineString(coords)
        g.add_edge(u, v, geometry=geom, length=geom.length, start=u)

    for a, b in [("U0", "U1"), ("U1", "U2"), ("U2", "U3"), ("D0", "D1"), ("D1", "D2"), ("D2", "D3")]:
        link(a, b)
    # crossovers only at 2 km and 4 km
    link("U1", "D1")
    link("U2", "D2")
    link("U2", "B1", via=[(4400, 80), (4750, 300)])
    link("B1", "B2", via=[(5400, 1100)])
    return g


class EdgeIndex:
    """Spatial index over edge geometries for fast candidate lookup."""

    def __init__(self, g: nx.Graph):
        self.g = g
        self.edges = list(g.edges())
        self.geoms = [g.edges[e]["geometry"] for e in self.edges]
        self.tree = STRtree(self.geoms)

    def candidates(self, x: float, y: float, radius: float):
        """Return (edge, offset_from_start, snapped_point, distance) for
        every edge within radius metres of (x, y), nearest first."""
        p = Point(x, y)
        out = []
        for i in self.tree.query(p.buffer(radius)):
            geom = self.geoms[i]
            d = geom.distance(p)
            if d <= radius:
                off = geom.project(p)
                out.append((self.edges[i], off, geom.interpolate(off), d))
        return sorted(out, key=lambda c: c[3])


def load_osm_around(lat: float, lon: float, dist_m: float, crs: str = BNG) -> nx.Graph:
    """Download running lines within dist_m metres of a point (a station or junction)."""
    import osmnx as ox

    g = ox.graph_from_point((lat, lon), dist=dist_m, custom_filter=RAIL_FILTER,
                            simplify=True, retain_all=False)
    g = ox.project_graph(g, to_crs=crs)
    return _to_undirected(g)


def save_network(g: nx.Graph, path) -> None:
    """Save a network as plain JSON, so a study can be rerun on exactly the
    same track layout even after OpenStreetMap has been edited."""
    import json

    data = {
        "nodes": {str(n): [round(d["x"], 2), round(d["y"], 2)] for n, d in g.nodes(data=True)},
        "edges": [[str(u), str(v), str(d["start"]), [[round(x, 2), round(y, 2)] for x, y in d["geometry"].coords]]
                  for u, v, d in g.edges(data=True)],
    }
    with open(path, "w") as f:
        json.dump(data, f, separators=(",", ":"))


def load_network(path) -> nx.Graph:
    """Read a network written by save_network."""
    import json

    with open(path) as f:
        data = json.load(f)
    g = nx.Graph()
    for n, (x, y) in data["nodes"].items():
        g.add_node(n, x=x, y=y)
    for u, v, start, coords in data["edges"]:
        geom = LineString(coords)
        g.add_edge(u, v, geometry=geom, length=geom.length, start=start)
    return g

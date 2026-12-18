import networkx as nx
from shapely.geometry import LineString

from railloc.evaluate import add_errors, summarise
from railloc.matching import hmm_match, nearest_edge_match
from railloc.network import EdgeIndex, _to_undirected, synthetic_network
from railloc.simulate import RunConfig, simulate_run


def run_both(seed):
    g = synthetic_network()
    run, route = simulate_run(g, RunConfig(seed=seed), ["U0", "U1", "D1", "D2", "D3"])
    idx = EdgeIndex(g)
    return (summarise(add_errors(nearest_edge_match(run, idx), route)),
            summarise(add_errors(hmm_match(run, idx), route)))


def test_hmm_beats_nearest_on_parallel_tracks():
    rates = []
    for seed in range(1, 11):
        near, hmm = run_both(seed)
        assert hmm["correct_track_rate"] > near["correct_track_rate"]
        rates.append(hmm["correct_track_rate"])
    # Individual runs can still pick the wrong parallel line for a whole
    # section (GPS noise is larger than the 4.5 m track spacing), so we
    # test the average rather than every run.
    assert sum(rates) / len(rates) > 0.9


def test_clean_gps_matches_almost_perfectly():
    g = synthetic_network()
    cfg = RunConfig(gps_sigma_m=0.5, outlier_rate=0, dropout_rate=0, seed=0)
    run, route = simulate_run(g, cfg, ["D0", "D1", "D2", "D3"])
    s = summarise(add_errors(hmm_match(run, EdgeIndex(g)), route))
    assert s["correct_track_rate"] == 1.0
    assert s["median_position_error_m"] < 1.0


def test_osmnx_style_graph_conversion():
    """osmnx returns a MultiDiGraph, some edges without geometry and some
    stored in the opposite direction. The converter must cope with both."""
    m = nx.MultiDiGraph()
    m.add_node(1, x=0.0, y=0.0); m.add_node(2, x=100.0, y=0.0); m.add_node(3, x=100.0, y=100.0)
    m.add_edge(1, 2)                                                  # no geometry
    m.add_edge(2, 1)                                                  # reverse duplicate
    m.add_edge(2, 3, geometry=LineString([(100, 100), (110, 50), (100, 0)]))  # stored backwards
    g = _to_undirected(m)
    assert g.number_of_edges() == 2
    e = g.edges[2, 3]
    start = g.nodes[e["start"]]
    assert tuple(e["geometry"].coords[0]) == (start["x"], start["y"])


def test_saved_network_round_trip(tmp_path):
    from railloc.network import load_network, save_network
    g = synthetic_network()
    save_network(g, tmp_path / "net.json")
    h = load_network(tmp_path / "net.json")
    assert h.number_of_edges() == g.number_of_edges()
    total = lambda x: sum(d["length"] for *_, d in x.edges(data=True))
    assert abs(total(h) - total(g)) < 0.1
    run, route = simulate_run(h, RunConfig(seed=3), ["U0", "U1", "D1", "D2", "D3"])
    assert summarise(add_errors(hmm_match(run, EdgeIndex(h)), route))["fixes_matched"] > 0

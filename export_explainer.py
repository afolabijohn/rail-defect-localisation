"""Export runs for the interactive explainer page on the portfolio site.

    python export_explainer.py        # after junction_study.py; writes results/explainer.json

Which runs are shown is fixed here, not picked by eye:
  typical   the median run at SHOWN_LAYOUT: the seed whose layout-model score at 8 m
            noise is closest to the median of its 30 runs (lowest seed on a tie),
            shown at each GPS noise level in the study
  hard      the run where the HMM did worst at 8 m noise, across all layouts
Coordinates are in metres, shifted so each layout starts near (0, 0).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from junction_study import DATA, JUNCTIONS, MAIN_NOISE_M, NOISE_M, route_for, slug
from railloc.evaluate import add_errors
from railloc.matching import hmm_match, nearest_edge_match
from railloc.network import EdgeIndex, load_network
from railloc.simulate import RunConfig, simulate_run

SHOWN_LAYOUT = "Clapham Junction"
MARGIN_M = 400  # track drawn around the route


def export_run(g, idx, seed: int, sigma: float, origin) -> dict:
    track, route = simulate_run(g, RunConfig(gps_sigma_m=sigma, seed=seed), route_for(g, seed))
    near = add_errors(nearest_edge_match(track, idx), route)
    hmm = add_errors(hmm_match(track, idx), route)
    ox, oy = origin
    xy = lambda x, y: None if np.isnan(x) else [round(x - ox, 1), round(y - oy, 1)]
    pos = lambda d: [None if np.isnan(x) else [round(x - ox, 1), round(y - oy, 1), int(ok)]
                     for x, y, ok in zip(d.match_x, d.match_y, d.on_true_track)]
    ok = lambda d: round(float(d.loc[d.match_x.notna(), "on_true_track"].mean()), 4)
    return {"seed": seed, "noise": sigma,
            "truth": [xy(x, y) for x, y in zip(track.true_x, track.true_y)],
            "gps": [xy(x, y) for x, y in zip(track.gps_x, track.gps_y)],
            "near": pos(near), "hmm": pos(hmm),
            "defects": [[int(i), d] for i, d in track.defect.items() if d],
            "rate": {"near": ok(near), "hmm": ok(hmm)}}


def layout_edges(g, runs, origin) -> list:
    pts = np.array([p for r in runs for p in r["truth"]])
    lo, hi = pts.min(0) - MARGIN_M, pts.max(0) + MARGIN_M
    ox, oy = origin
    out = []
    for *_, d in g.edges(data=True):
        c = np.array(d["geometry"].coords) - origin
        if ((c >= lo) & (c <= hi)).all(1).any():
            out.append([[round(x, 1), round(y, 1)] for x, y in c])
    return out


def main() -> None:
    runs = pd.read_csv("results/junction_runs.csv")
    hmm = runs[(runs.method == "HMM (Viterbi)") & (runs.noise_m == MAIN_NOISE_M)]
    hard = hmm.loc[hmm.correct_track_rate.idxmin()]
    here = hmm[hmm.junction == SHOWN_LAYOUT].sort_values("seed")
    typical = int(here.loc[(here.correct_track_rate - here.correct_track_rate.median()).abs().idxmin(), "seed"])
    wanted = [(SHOWN_LAYOUT, typical, s, "typical") for s in NOISE_M]
    wanted.append((hard.junction, int(hard.seed), MAIN_NOISE_M, "hard"))

    layouts, shown = {}, []
    for name in dict.fromkeys(w[0] for w in wanted):
        g = load_network(DATA / f"{slug(name)}.json")
        idx = EdgeIndex(g)
        origin = np.array([min(d["x"] for _, d in g.nodes(data=True)), min(d["y"] for _, d in g.nodes(data=True))])
        mine = []
        for _, seed, sigma, kind in [w for w in wanted if w[0] == name]:
            r = export_run(g, idx, seed, sigma, origin)
            r.update(layout=name, kind=kind)
            mine.append(r)
        layouts[name] = layout_edges(g, mine, origin)
        shown += mine
    # The page's numbers must agree with the study's.
    for r in shown:
        row = runs[(runs.junction == r["layout"]) & (runs.seed == r["seed"]) & (runs.noise_m == r["noise"])]
        assert abs(row[row.method == "HMM (Viterbi)"].correct_track_rate.iloc[0] - r["rate"]["hmm"]) < 1e-3
    out = {"attribution": "Track layout © OpenStreetMap contributors (ODbL)", "layouts": layouts,
           "runs": sorted(shown, key=lambda r: (r["kind"] == "hard", r["noise"]))}
    with open("results/explainer.json", "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"Wrote results/explainer.json: {len(shown)} runs, "
          + ", ".join(f"{k} {len(v)} track sections" for k, v in layouts.items()))


if __name__ == "__main__":
    main()

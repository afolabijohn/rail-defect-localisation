"""Real track layouts: does the HMM still beat nearest-track snapping?

    python junction_study.py --download   # once: fetch layouts into data/junctions/
    python junction_study.py              # run the study, write results/

The synthetic test network was built to be hard (two long parallel lines),
so it may flatter the HMM. This study repeats the comparison on the real
running lines around four busy UK stations, taken from OpenStreetMap.

Design, fixed before the first run (do not change it to improve a result):
  layouts   the four JUNCTIONS below, running lines within RADIUS_M of the
            station, downloaded once and saved, so later runs use exactly
            the same track even if OpenStreetMap is edited
  runs      RUNS simulated inspection runs per layout and GPS noise level;
            seed k picks the same route at every noise level
  route     a random path of at least MIN_ROUTE_M through the layout
  noise     GPS noise of 4, 8 and 16 m; 8 m is the main result (the same
            setting as the synthetic benchmark). Outliers and dropouts as
            in RunConfig. The HMM always assumes 8 m, as it would not know
            the true noise in practice.
  measure   share of GPS fixes placed on the true track, and defects
            placed on the true track
Limits:
  * the GPS is still simulated; only the track layout is real. No public
    data records both a train's GPS and the track it was actually on.
  * before writing this, one exploratory run on the whole of Derby had
    been seen (nearest 79%, HMM 85% of fixes on the right track).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from railloc.evaluate import add_errors, summarise
from railloc.matching import hmm_match, nearest_edge_match
from railloc.network import EdgeIndex, load_network, load_osm_around, save_network
from railloc.simulate import RunConfig, pick_long_route, simulate_run

JUNCTIONS = {  # name: (latitude, longitude) of the station
    "Clapham Junction": (51.4643, -0.1704),
    "Crewe": (53.0890, -2.4330),
    "York": (53.9580, -1.0930),
    "Derby": (52.9163, -1.4634),
}
RADIUS_M = 2000
RUNS = 30
NOISE_M = [4.0, 8.0, 16.0]
MAIN_NOISE_M = 8.0
MIN_ROUTE_M = 2500
DATA = Path("data/junctions")

PREDICTIONS = {  # written before the first run
    "hmm_beats_nearest": "HMM places more fixes on the right track than nearest snapping at every layout (8 m noise)",
    "smaller_gain": "The gain is smaller than on the synthetic network (60% -> 96%), because real layouts "
                    "are not all long parallel pairs",
    "noise": "Both methods get worse as noise rises from 4 to 16 m; nearest snapping falls faster",
    "defects": "HMM places at least 90% of defects on the right track at 8 m noise",
}


def slug(name: str) -> str:
    return name.lower().replace(" ", "_")


def download() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name, (lat, lon) in JUNCTIONS.items():
        print(f"Downloading {name} ...", flush=True)
        g = load_osm_around(lat, lon, RADIUS_M)
        save_network(g, DATA / f"{slug(name)}.json")
        km = sum(d["length"] for *_, d in g.edges(data=True)) / 1000
        print(f"  {g.number_of_nodes()} nodes, {g.number_of_edges()} track sections, {km:.1f} km", flush=True)


def route_for(g, seed: int) -> list:
    """The route for a seed, the same at every noise level."""
    import numpy as np
    return pick_long_route(g, np.random.default_rng([seed, 2026]), MIN_ROUTE_M)


def run() -> pd.DataFrame:
    rows = []
    for name in JUNCTIONS:
        g = load_network(DATA / f"{slug(name)}.json")
        idx = EdgeIndex(g)
        for seed in range(1, RUNS + 1):
            path = route_for(g, seed)
            for sigma in NOISE_M:
                track, route = simulate_run(g, RunConfig(gps_sigma_m=sigma, seed=seed), path)
                for method, fn in [("Nearest track", nearest_edge_match), ("HMM (Viterbi)", hmm_match)]:
                    s = summarise(add_errors(fn(track, idx), route))
                    hit, total = map(int, s["defects_on_correct_track"].split("/"))
                    rows.append({"junction": name, "noise_m": sigma, "seed": seed, "method": method,
                                 "route_km": round(route.length / 1000, 2),
                                 "raw_gps_median_error_m": s["raw_gps_median_error_m"],
                                 "correct_track_rate": s["correct_track_rate"],
                                 "median_error_m": s["median_position_error_m"],
                                 "defect_hits": hit, "defect_total": total})
        print(f"{name}: done", flush=True)
    return pd.DataFrame(rows)


def report(df: pd.DataFrame) -> str:
    main = df[df.noise_m == MAIN_NOISE_M]
    by_layout = main.pivot_table(index="junction", columns="method", values="correct_track_rate", aggfunc="mean")
    worst = main.pivot_table(index="junction", columns="method", values="correct_track_rate", aggfunc="min")
    defects = main.groupby("method")[["defect_hits", "defect_total"]].sum()
    by_noise = df.pivot_table(index="noise_m", columns="method", values="correct_track_rate", aggfunc="mean")
    pct = lambda x: f"{x:.1%}"
    lines = ["# Real track layouts", "", f"Produced by `python junction_study.py`: {RUNS} runs per layout and noise level, "
             f"running lines within {RADIUS_M:,} m of each station (OpenStreetMap, saved in `data/junctions/`).", "",
             f"## Fixes on the correct track, {MAIN_NOISE_M:g} m GPS noise (mean of runs; worst run in brackets)", "",
             "| Layout | Nearest track | HMM (Viterbi) |", "|---|---|---|"]
    for j in by_layout.index:
        lines.append(f"| {j} | {pct(by_layout.loc[j, 'Nearest track'])} ({pct(worst.loc[j, 'Nearest track'])}) "
                     f"| {pct(by_layout.loc[j, 'HMM (Viterbi)'])} ({pct(worst.loc[j, 'HMM (Viterbi)'])}) |")
    lines += ["", "## Defects on the correct track, all layouts", "", "| Method | Defects |", "|---|---|"]
    for m, r in defects.iterrows():
        lines.append(f"| {m} | {r.defect_hits} of {r.defect_total} ({pct(r.defect_hits / r.defect_total)}) |")
    lines += ["", "## By GPS noise, all layouts", "", "| GPS noise | Nearest track | HMM (Viterbi) |", "|---|---|---|"]
    for n, r in by_noise.iterrows():
        lines.append(f"| {n:g} m | {pct(r['Nearest track'])} | {pct(r['HMM (Viterbi)'])} |")
    lines += ["", "## Predictions (written before the first run)", ""]
    lines += [f"- {v}" for v in PREDICTIONS.values()]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="fetch the layouts from OpenStreetMap first")
    args = ap.parse_args()
    if args.download:
        download()
    df = run()
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/junction_runs.csv", index=False)
    md = report(df)
    Path("results/junctions.md").write_text(md)
    print("\n" + md)

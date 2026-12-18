"""End to end: build the network, simulate a run, match, evaluate, map.

Examples
  python run_pipeline.py --place "Derby, England, United Kingdom"
  python run_pipeline.py --synthetic
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from railloc.evaluate import add_errors, summarise
from railloc.matching import hmm_match, nearest_edge_match
from railloc.network import EdgeIndex, load_osm_network, synthetic_network
from railloc.simulate import RunConfig, simulate_run
from railloc.viz import make_map


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--place", default="Derby, England, United Kingdom")
    ap.add_argument("--synthetic", action="store_true", help="use the built-in test network (no internet)")
    ap.add_argument("--gps-sigma", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(exist_ok=True)
    if args.synthetic:
        g, path = synthetic_network(), ["U0", "U1", "D1", "D2", "D3"]
    else:
        print(f"Downloading rail network for {args.place} from OpenStreetMap...")
        g, path = load_osm_network(args.place), None
    print(f"Network: {g.number_of_nodes()} nodes, {g.number_of_edges()} track sections, "
          f"{sum(d['length'] for *_, d in g.edges(data=True)) / 1000:.1f} km")

    cfg = RunConfig(gps_sigma_m=args.gps_sigma, seed=args.seed)
    run, route = simulate_run(g, cfg, path)
    print(f"Simulated run: {route.length / 1000:.1f} km, {len(run)} GPS fixes, "
          f"{(run.defect != '').sum()} defects")

    index = EdgeIndex(g)
    results = {}
    for name, fn in [("nearest_edge", nearest_edge_match), ("hmm", hmm_match)]:
        scored = add_errors(fn(run, index), route)
        results[name] = summarise(scored)
        scored.to_csv(out / f"run_{name}.csv", index=False)
        if name == "hmm":
            make_map(g, route, scored, str(out / "map.html"), synthetic=args.synthetic)

    table = pd.DataFrame(results)
    print("\n" + table.to_string())
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved results and an interactive map to {out.resolve()}")


if __name__ == "__main__":
    main()

"""Repeat the synthetic experiment over many random seeds and report the
average performance of each matcher. Single runs are noisy, so this is
the fair way to compare methods.

  python benchmark.py --runs 30

Per-run results are saved to results/benchmark_runs.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from railloc.evaluate import add_errors, summarise
from railloc.matching import hmm_match, nearest_edge_match
from railloc.network import EdgeIndex, synthetic_network
from railloc.simulate import RunConfig, simulate_run

ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=int, default=30)
args = ap.parse_args()

g = synthetic_network()
idx = EdgeIndex(g)
records = []
for seed in range(1, args.runs + 1):
    run, route = simulate_run(g, RunConfig(seed=seed), ["U0", "U1", "D1", "D2", "D3"])
    for name, fn in [("Nearest track", nearest_edge_match), ("HMM (Viterbi)", hmm_match)]:
        s = summarise(add_errors(fn(run, idx), route))
        hit, total = map(int, s["defects_on_correct_track"].split("/"))
        records.append({"seed": seed, "method": name, "raw_gps_median_error_m": s["raw_gps_median_error_m"],
                        "correct_track_rate": s["correct_track_rate"],
                        "median_error_m": s["median_position_error_m"],
                        "p95_error_m": s["p95_position_error_m"],
                        "defect_hits": hit, "defect_total": total})

df = pd.DataFrame(records)
Path("results").mkdir(exist_ok=True)
df.to_csv("results/benchmark_runs.csv", index=False)
summary = df.groupby("method").agg(
    correct_track=("correct_track_rate", "mean"),
    worst_run=("correct_track_rate", "min"),
    raw_gps_median_error_m=("raw_gps_median_error_m", "mean"),
    median_error_m=("median_error_m", "mean"),
    p95_error_m=("p95_error_m", "mean"),
    defects_right_track=("defect_hits", "sum"),
    defects=("defect_total", "sum"),
)
print(summary.round(3).to_string())

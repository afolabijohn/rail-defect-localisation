"""Score a map matching result against the simulated ground truth."""
from __future__ import annotations

import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point

ON_TRACK_TOLERANCE_M = 1.0  # matched point must sit on the true track


def add_errors(matched: pd.DataFrame, route: LineString) -> pd.DataFrame:
    out = matched.copy()
    ok = out.match_x.notna()
    out["pos_error_m"] = np.hypot(out.match_x - out.true_x, out.match_y - out.true_y)
    out["on_true_track"] = False
    out["along_track_error_m"] = np.nan
    for i in out.index[ok]:
        p = Point(out.at[i, "match_x"], out.at[i, "match_y"])
        out.at[i, "on_true_track"] = route.distance(p) < ON_TRACK_TOLERANCE_M
        if out.at[i, "on_true_track"]:
            out.at[i, "along_track_error_m"] = abs(route.project(p) - out.at[i, "true_chainage_m"])
    out.loc[~ok, "pos_error_m"] = np.nan
    return out


def summarise(scored: pd.DataFrame) -> dict:
    ok = scored.match_x.notna()
    raw = np.hypot(scored.gps_x - scored.true_x, scored.gps_y - scored.true_y)
    defects = scored[(scored.defect != "") & ok]
    return {
        "fixes_matched": int(ok.sum()),
        "raw_gps_median_error_m": round(float(np.nanmedian(raw)), 2),
        "median_position_error_m": round(float(scored.loc[ok, "pos_error_m"].median()), 2),
        "p95_position_error_m": round(float(scored.loc[ok, "pos_error_m"].quantile(0.95)), 2),
        "correct_track_rate": round(float(scored.loc[ok, "on_true_track"].mean()), 4),
        "defects_on_correct_track": f"{int(defects.on_true_track.sum())}/{len(defects)}",
        "defect_median_along_track_error_m": round(float(defects.along_track_error_m.median()), 2)
        if defects.on_true_track.any() else None,
    }

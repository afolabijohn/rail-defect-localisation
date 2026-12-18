"""Interactive map of the network, the GPS trace and localised defects."""
from __future__ import annotations

import folium
import networkx as nx
import pandas as pd
from pyproj import Transformer
from shapely.geometry import LineString

from .network import BNG


def make_map(g: nx.Graph, route: LineString, scored: pd.DataFrame, path: str, crs: str = BNG,
             synthetic: bool = False) -> None:
    # The synthetic network has made-up coordinates, so shift it onto Derby for display.
    shift = (435000, 336000) if synthetic else (0, 0)
    tf = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    def ll(x, y):
        lon, lat = tf.transform(x + shift[0], y + shift[1])
        return lat, lon

    first = scored.dropna(subset=["match_x"]).iloc[0]
    m = folium.Map(location=ll(first.true_x, first.true_y), zoom_start=14, tiles="OpenStreetMap")

    net = folium.FeatureGroup(name="Rail network")
    for _, _, d in g.edges(data=True):
        folium.PolyLine([ll(x, y) for x, y in d["geometry"].coords], color="#888", weight=2).add_to(net)
    net.add_to(m)

    folium.PolyLine([ll(x, y) for x, y in route.coords], color="#2e7d32", weight=5, opacity=0.5,
                    tooltip="True route").add_to(folium.FeatureGroup(name="True route").add_to(m))

    gps = folium.FeatureGroup(name="Raw GPS fixes", show=False)
    for r in scored.dropna(subset=["gps_x"]).itertuples():
        folium.CircleMarker(ll(r.gps_x, r.gps_y), radius=2, color="#e65100", fill=True).add_to(gps)
    gps.add_to(m)

    matched = folium.FeatureGroup(name="Matched positions")
    for r in scored.dropna(subset=["match_x"]).itertuples():
        colour = "#1565c0" if r.on_true_track else "#c62828"
        folium.CircleMarker(ll(r.match_x, r.match_y), radius=2, color=colour, fill=True).add_to(matched)
    matched.add_to(m)

    defects = folium.FeatureGroup(name="Localised defects")
    for r in scored[(scored.defect != "") & scored.match_x.notna()].itertuples():
        err = "n/a" if pd.isna(r.along_track_error_m) else f"{r.along_track_error_m:.1f} m"
        popup = (f"<b>{r.defect}</b><br>true chainage {r.true_chainage_m:.0f} m<br>"
                 f"along-track error {err}<br>correct track: {'yes' if r.on_true_track else 'no'}")
        folium.Marker(ll(r.match_x, r.match_y), popup=popup,
                      icon=folium.Icon(color="red" if not r.on_true_track else "blue", icon="warning-sign")).add_to(defects)
    defects.add_to(m)

    folium.LayerControl().add_to(m)
    m.save(path)

"""Navires (dernière valeur connue) et enrichissement des positions.

Équivalents SQL : ``sql/03_navires.sql`` et ``sql/04_enrichissement.sql``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.transform.ais_codes import SHIP_CATEGORY_FR, nav_status_label
from src.utils.geo import grid_cell, haversine_km, nearest_point

VESSEL_COLUMNS = ["mmsi", "name", "imo", "callsign", "ship_category", "ship_category_fr",
                  "length", "width", "draught", "destination", "last_seen_static"]


def build_vessels(decl: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par MMSI : dernière valeur NON NULLE de chaque attribut statique."""
    if decl.empty:
        return pd.DataFrame(columns=VESSEL_COLUMNS)
    d = decl.sort_values("ts", kind="stable").copy()
    d["ship_category"] = d["ship_category"].where(d["ship_category"] != "unknown")
    for col in ("length", "width", "draught"):
        d[col] = d[col].where(d[col] > 0)
    agg = d.groupby("mmsi").agg(
        name=("name", "last"), imo=("imo", "last"), callsign=("callsign", "last"),
        ship_category=("ship_category", "last"), length=("length", "last"),
        width=("width", "last"), draught=("draught", "last"),
        destination=("destination", "last"), last_seen_static=("ts", "max"),
    ).reset_index()
    agg["ship_category"] = agg["ship_category"].fillna("unknown")
    agg["ship_category_fr"] = agg["ship_category"].map(SHIP_CATEGORY_FR)
    return agg[VESSEL_COLUMNS]


def assign_segments(df: pd.DataFrame, gap_min: float) -> pd.DataFrame:
    """Segmente les trajectoires : nouveau segment si l'écart dépasse ``gap_min`` minutes.

    Ajoute ``gap_prev_min`` (écart au point précédent), ``step_km`` (distance au
    point précédent dans le même segment) et ``segment_id`` (``mmsi-n``).
    """
    d = df.sort_values(["mmsi", "ts"], kind="stable").reset_index(drop=True)
    g = d.groupby("mmsi", sort=False)
    prev_ts = g["ts"].shift()
    d["gap_prev_min"] = (d["ts"] - prev_ts).dt.total_seconds() / 60
    new_seg = d["gap_prev_min"].isna() | (d["gap_prev_min"] > gap_min)
    seg_num = new_seg.astype(int).groupby(d["mmsi"]).cumsum()
    d["segment_id"] = d["mmsi"].astype(str) + "-" + seg_num.astype(str)
    step = haversine_km(g["lat"].shift(), g["lon"].shift(), d["lat"], d["lon"])
    d["step_km"] = np.where(new_seg, 0.0, np.nan_to_num(step))
    return d


def enrich_positions(clean: pd.DataFrame, vessels: pd.DataFrame, ports: pd.DataFrame,
                     weather: pd.DataFrame | None, cfg: dict) -> pd.DataFrame:
    """Positions propres + navire + port le plus proche + météo + segments."""
    d = clean.merge(vessels[["mmsi", "ship_category", "length", "draught"]], on="mmsi", how="left")
    d["ship_category"] = d["ship_category"].fillna("unknown")
    d["nav_status_label"] = d["nav_status_code"].map(nav_status_label)

    idx, dist = nearest_point(d["lat"], d["lon"], ports["lat"], ports["lon"])
    d["port_id"] = ports["port_id"].to_numpy()[idx]
    d["dist_port_km"] = np.round(dist, 4)
    d["in_port"] = dist <= ports["radius_km"].to_numpy()[idx]

    res_w = cfg["zone"]["weather_grid_resolution_deg"]
    d["cell_lat"] = grid_cell(d["lat"], res_w)
    d["cell_lon"] = grid_cell(d["lon"], res_w)
    d["hour"] = d["ts"].dt.floor("h")
    if weather is not None and not weather.empty:
        w = weather.rename(columns={"time": "hour"})[
            ["hour", "cell_lat", "cell_lon", "wave_height_m", "wind_speed_kn"]].copy()
        w["cell_lat"], w["cell_lon"] = w["cell_lat"].round(6), w["cell_lon"].round(6)
        d = d.merge(w, on=["hour", "cell_lat", "cell_lon"], how="left")
    else:
        d["wave_height_m"], d["wind_speed_kn"] = np.nan, np.nan
    d = d.drop(columns=["cell_lat", "cell_lon", "hour"])
    return assign_segments(d, cfg["trajectories"]["gap_new_segment_min"])

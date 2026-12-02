"""Trajectoires (segments) et périodes de silence AIS.

Équivalent SQL : ``sql/05_trajectoires.sql``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.geo import KM_PER_NM, haversine_km


def build_trajectories(pos: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par segment : durée, distance parcourue, vitesses, ports de départ/arrivée."""
    d = pos.sort_values(["mmsi", "ts"], kind="stable")
    g = d.groupby("segment_id", sort=False)
    out = g.agg(
        mmsi=("mmsi", "first"), ship_category=("ship_category", "first"),
        start_ts=("ts", "min"), end_ts=("ts", "max"), n_points=("ts", "size"),
        distance_km=("step_km", "sum"), mean_sog_kn=("sog", "mean"), max_sog_kn=("sog", "max"),
        start_lat=("lat", "first"), start_lon=("lon", "first"),
        end_lat=("lat", "last"), end_lon=("lon", "last"),
        _p0=("port_id", "first"), _in0=("in_port", "first"),
        _p1=("port_id", "last"), _in1=("in_port", "last"),
    ).reset_index()
    # Port de départ / d'arrivée uniquement si le premier / dernier point est dans un port.
    out["start_port"] = out["_p0"].where(out["_in0"].astype(bool))
    out["end_port"] = out["_p1"].where(out["_in1"].astype(bool))
    out = out.drop(columns=["_p0", "_in0", "_p1", "_in1"])
    out["duration_h"] = (out["end_ts"] - out["start_ts"]).dt.total_seconds() / 3600
    with np.errstate(divide="ignore", invalid="ignore"):
        out["avg_speed_kn"] = np.where(out["duration_h"] > 0,
                                       out["distance_km"] / KM_PER_NM / out["duration_h"], np.nan)
    out["distance_km"] = out["distance_km"].round(3)
    return out


def detect_dark_periods(pos: pd.DataFrame, min_gap_h: float) -> pd.DataFrame:
    """Silences AIS > ``min_gap_h`` heures commencés et terminés hors d'un port."""
    d = pos.sort_values(["mmsi", "ts"], kind="stable")
    g = d.groupby("mmsi", sort=False)
    d = d.assign(prev_ts=g["ts"].shift(), prev_lat=g["lat"].shift(), prev_lon=g["lon"].shift(),
                 prev_in_port=g["in_port"].shift())
    gap_h = (d["ts"] - d["prev_ts"]).dt.total_seconds() / 3600
    at_sea = (d["prev_in_port"] == False) & (d["in_port"] == False)  # noqa: E712
    m = (gap_h > min_gap_h) & at_sea
    out = d.loc[m, ["mmsi", "ship_category", "prev_ts", "ts", "prev_lat", "prev_lon", "lat", "lon"]]
    out = out.rename(columns={"prev_ts": "gap_start", "ts": "gap_end", "prev_lat": "start_lat",
                              "prev_lon": "start_lon", "lat": "end_lat", "lon": "end_lon"})
    out["gap_h"] = gap_h[m].round(3)
    out["gap_distance_km"] = haversine_km(out["start_lat"], out["start_lon"],
                                          out["end_lat"], out["end_lon"]).round(3)
    return out.reset_index(drop=True)

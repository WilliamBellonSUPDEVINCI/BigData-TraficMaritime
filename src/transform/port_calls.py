"""Détection des arrêts, des escales et des mouillages.

Équivalent SQL : ``sql/06_escales.sql``.

* **Arrêt** : suite de points quasi immobiles (SOG < 0,5 nœud) d'au moins
  20 minutes, sans silence de plus de ``max_gap_inside_stop_min``.
* **Escale** : arrêt dont le barycentre est dans le rayon d'un port.
* **Mouillage** : arrêt hors port, à moins de ``anchorage_radius_km`` d'un port
  (rattaché à ce port) ; sinon « arrêt en mer ».
* **Temps d'attente** : délai entre le début du mouillage qui précède
  l'escale (même navire, même port) et l'arrivée à quai.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.geo import nearest_point

STOP_COLUMNS = ["stop_id", "mmsi", "ship_category", "kind", "port_id", "dist_port_km",
                "start_ts", "end_ts", "duration_min", "n_points", "lat", "lon",
                "start_observed", "end_observed"]


def stop_episodes(pos: pd.DataFrame, speed_thr: float, max_gap_min: float) -> pd.DataFrame:
    """Regroupe les points immobiles consécutifs en épisodes (« gaps and islands »)."""
    d = pos.sort_values(["mmsi", "ts"], kind="stable").reset_index(drop=True)
    g = d.groupby("mmsi", sort=False)
    stat = (d["sog"] < speed_thr).fillna(False)
    gap_prev = (d["ts"] - g["ts"].shift()).dt.total_seconds() / 60
    gap_next = (g["ts"].shift(-1) - d["ts"]).dt.total_seconds() / 60
    new_ep = (stat != stat.groupby(d["mmsi"]).shift()) | gap_prev.isna() | (gap_prev > max_gap_min)
    d["_ep"] = new_ep.astype(int).groupby(d["mmsi"]).cumsum()
    # Arrivée / départ observés : le navire est suivi juste avant / juste après l'arrêt.
    d["_seen_before"] = gap_prev.notna() & (gap_prev <= max_gap_min)
    d["_seen_after"] = gap_next.notna() & (gap_next <= max_gap_min)
    s = d[stat]
    if s.empty:
        return pd.DataFrame(columns=["mmsi", "_ep", "ship_category", "start_ts", "end_ts",
                                     "n_points", "lat", "lon", "start_observed", "end_observed"])
    ep = s.groupby(["mmsi", "_ep"], sort=False).agg(
        ship_category=("ship_category", "first"), start_ts=("ts", "min"), end_ts=("ts", "max"),
        n_points=("ts", "size"), lat=("lat", "mean"), lon=("lon", "mean"),
        start_observed=("_seen_before", "first"), end_observed=("_seen_after", "last"),
    ).reset_index()
    return ep


def detect_stops(pos: pd.DataFrame, ports: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Arrêts ≥ ``min_duration_min`` classés en escale / mouillage / arrêt en mer."""
    sc, pc = cfg["stops"], cfg["ports"]
    ep = stop_episodes(pos, sc["speed_threshold_kn"], sc["max_gap_inside_stop_min"])
    if ep.empty:
        return pd.DataFrame(columns=STOP_COLUMNS)
    ep["duration_min"] = (ep["end_ts"] - ep["start_ts"]).dt.total_seconds() / 60
    ep = ep[ep["duration_min"] >= sc["min_duration_min"]].copy()
    if ep.empty:
        return pd.DataFrame(columns=STOP_COLUMNS)
    idx, dist = nearest_point(ep["lat"], ep["lon"], ports["lat"], ports["lon"])
    ep["port_id"] = ports["port_id"].to_numpy()[idx]
    ep["dist_port_km"] = np.round(dist, 4)
    radius = ports["radius_km"].to_numpy()[idx]
    ep["kind"] = np.select([dist <= radius, dist <= pc["anchorage_radius_km"]],
                           ["escale", "mouillage"], default="arret_en_mer")
    ep.loc[ep["kind"] == "arret_en_mer", "port_id"] = None
    ep["stop_id"] = ep["mmsi"].astype(str) + "-" + ep["start_ts"].dt.strftime("%Y%m%d%H%M")
    return ep[STOP_COLUMNS].sort_values(["mmsi", "start_ts"]).reset_index(drop=True)


def build_port_calls(stops: pd.DataFrame, ports: pd.DataFrame, decl: pd.DataFrame,
                     cfg: dict) -> pd.DataFrame:
    """Escales : fusion des arrêts à quai successifs, attente au mouillage, écart d'ETA."""
    sc = cfg["stops"]
    calls = stops[stops["kind"] == "escale"].sort_values(["mmsi", "start_ts"]).copy()
    if calls.empty:
        return pd.DataFrame()
    g = calls.groupby("mmsi", sort=False)
    gap = (calls["start_ts"] - g["end_ts"].shift()).dt.total_seconds() / 60
    new_call = (calls["port_id"] != g["port_id"].shift()) | gap.isna() | (gap > sc["merge_gap_min"])
    calls["_call"] = new_call.astype(int).groupby(calls["mmsi"]).cumsum()
    esc = calls.groupby(["mmsi", "_call"], sort=False).agg(
        port_id=("port_id", "first"), ship_category=("ship_category", "first"),
        arrival_ts=("start_ts", "min"), departure_ts=("end_ts", "max"),
        n_stops=("stop_id", "size"), lat=("lat", "mean"), lon=("lon", "mean"),
        arrival_observed=("start_observed", "first"), departure_observed=("end_observed", "last"),
    ).reset_index().drop(columns="_call")
    esc["escale_id"] = esc["mmsi"].astype(str) + "-" + esc["port_id"] + "-" \
        + esc["arrival_ts"].dt.strftime("%Y%m%d%H%M")
    esc["duration_h"] = (esc["departure_ts"] - esc["arrival_ts"]).dt.total_seconds() / 3600
    esc["prev_departure_ts"] = esc.groupby("mmsi")["departure_ts"].shift()
    esc = _attach_waiting(esc, stops, sc["wait_link_max_h"])
    esc = _attach_declared_eta(esc, decl, cfg["eta_check"])
    esc = esc.merge(ports[["port_id", "port_name"]], on="port_id", how="left")
    cols = ["escale_id", "mmsi", "ship_category", "port_id", "port_name", "arrival_ts",
            "departure_ts", "duration_h", "n_stops", "anchorage_start_ts", "wait_h",
            "declared_eta", "eta_gap_h", "arrival_observed", "departure_observed", "lat", "lon",
            "prev_departure_ts"]
    return esc[cols].sort_values(["arrival_ts", "mmsi"]).reset_index(drop=True)


def _attach_waiting(esc: pd.DataFrame, stops: pd.DataFrame, max_h: float) -> pd.DataFrame:
    """Rattache le mouillage précédant l'escale (même navire, même port)."""
    anch = stops.loc[stops["kind"] == "mouillage", ["mmsi", "port_id", "start_ts", "end_ts"]]
    m = esc[["escale_id", "mmsi", "port_id", "arrival_ts", "prev_departure_ts"]].merge(
        anch, on=["mmsi", "port_id"], how="inner")
    ok = (m["end_ts"] <= m["arrival_ts"]) \
        & (m["end_ts"] >= m["arrival_ts"] - pd.Timedelta(hours=max_h)) \
        & (m["prev_departure_ts"].isna() | (m["start_ts"] >= m["prev_departure_ts"]))
    first = m[ok].groupby("escale_id")["start_ts"].min().rename("anchorage_start_ts")
    out = esc.merge(first, on="escale_id", how="left")
    out["wait_h"] = ((out["arrival_ts"] - out["anchorage_start_ts"]).dt.total_seconds() / 3600).fillna(0.0)
    return out


def _attach_declared_eta(esc: pd.DataFrame, decl: pd.DataFrame, ec: dict) -> pd.DataFrame:
    """Dernière ETA déclarée entre ``lookback_h`` et ``min_lead_h`` heures avant l'arrivée."""
    d = decl.loc[decl["eta_declared"].notna(), ["mmsi", "ts", "eta_declared"]]
    m = esc[["escale_id", "mmsi", "arrival_ts"]].merge(d, on="mmsi", how="inner")
    ok = (m["ts"] <= m["arrival_ts"] - pd.Timedelta(hours=ec["min_lead_h"])) \
        & (m["ts"] >= m["arrival_ts"] - pd.Timedelta(hours=ec["lookback_h"]))
    last = m[ok].sort_values("ts").groupby("escale_id").tail(1)[["escale_id", "eta_declared"]]
    out = esc.merge(last.rename(columns={"eta_declared": "declared_eta"}), on="escale_id", how="left")
    out["declared_eta"] = pd.to_datetime(out["declared_eta"], utc=True)
    gap = (out["arrival_ts"] - out["declared_eta"]).dt.total_seconds() / 3600
    out["eta_gap_h"] = gap.where(gap.abs() <= ec["max_abs_gap_h"])
    out.loc[out["eta_gap_h"].isna(), "declared_eta"] = pd.NaT
    return out

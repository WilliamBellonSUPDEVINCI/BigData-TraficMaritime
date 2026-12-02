"""Météo marine horaire sur une grille couvrant la zone d'étude.

* Open-Meteo Marine API : hauteur des vagues, houle, période ;
* Open-Meteo Archive API (ERA5) : vent à 10 m.

Les deux API acceptent plusieurs coordonnées par requête (listes séparées par
des virgules) : la grille est interrogée par paquets. Les cellules sur la
terre ferme renvoient des valeurs marines nulles, ce qui est attendu.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.utils.retry import http_get

log = logging.getLogger(__name__)


def grid_points(bboxes: list, resolution: float) -> pd.DataFrame:
    """Centres des cellules de la grille météo couvrant les bounding boxes."""
    pts = []
    for (la0, lo0), (la1, lo1) in bboxes:
        lats = np.arange(np.floor(min(la0, la1) / resolution) * resolution,
                         max(la0, la1), resolution) + resolution / 2
        lons = np.arange(np.floor(min(lo0, lo1) / resolution) * resolution,
                         max(lo0, lo1), resolution) + resolution / 2
        pts += [(round(a, 6), round(o, 6)) for a in lats for o in lons]
    return pd.DataFrame(sorted(set(pts)), columns=["cell_lat", "cell_lon"])


def _fetch(url: str, points: pd.DataFrame, variables: list[str], start: str, end: str,
           extra: dict, batch: int, timeout: float) -> pd.DataFrame:
    frames = []
    for i in range(0, len(points), batch):
        sub = points.iloc[i:i + batch]
        params = {
            "latitude": ",".join(f"{v:.4f}" for v in sub["cell_lat"]),
            "longitude": ",".join(f"{v:.4f}" for v in sub["cell_lon"]),
            "hourly": ",".join(variables), "start_date": start, "end_date": end,
            "timezone": "GMT", **extra,
        }
        payload = http_get(url, params=params, timeout=timeout).json()
        payload = payload if isinstance(payload, list) else [payload]
        for (_, p), item in zip(sub.iterrows(), payload):
            hourly = item.get("hourly", {})
            df = pd.DataFrame({v: hourly.get(v) for v in variables})
            df["time"] = pd.to_datetime(hourly.get("time"), utc=True)
            df["cell_lat"], df["cell_lon"] = p["cell_lat"], p["cell_lon"]
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_weather(cfg: dict, bboxes: list, start: str, end: str) -> pd.DataFrame:
    """Météo horaire (vagues + vent) par cellule, période [start, end] incluse."""
    om = cfg["open_meteo"]
    points = grid_points(bboxes, cfg["zone"]["weather_grid_resolution_deg"])
    log.info("Open-Meteo : %s cellules, du %s au %s", len(points), start, end)
    marine = _fetch(om["marine_url"], points, om["marine_variables"], start, end, {},
                    om["max_points_per_request"], om["timeout_s"])
    wind = _fetch(om["wind_url"], points, om["wind_variables"], start, end,
                  {"wind_speed_unit": om["wind_speed_unit"]},
                  om["max_points_per_request"], om["timeout_s"])
    out = marine.merge(wind, on=["time", "cell_lat", "cell_lon"], how="outer")
    out = out.rename(columns={"wind_speed_10m": "wind_speed_kn",
                              "wind_direction_10m": "wind_dir_deg",
                              "wave_height": "wave_height_m",
                              "swell_wave_height": "swell_height_m",
                              "wave_period": "wave_period_s"})
    out["weather_date"] = out["time"].dt.date
    return out

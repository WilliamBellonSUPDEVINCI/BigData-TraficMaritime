"""Fonctions géographiques vectorisées (équivalents locaux de ST_DISTANCE...)."""
from __future__ import annotations

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088
KM_PER_NM = 1.852


def haversine_km(lat1, lon1, lat2, lon2):
    """Distance orthodromique (km) entre deux points ou tableaux de points."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def bearing_deg(lat1, lon1, lat2, lon2):
    """Cap initial (degrés, 0 = nord) du point 1 vers le point 2."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360.0) % 360.0


def angle_diff_deg(a, b):
    """Écart angulaire absolu (0-180°) entre deux caps."""
    d = np.abs((np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) % 360.0)
    return np.where(d > 180.0, 360.0 - d, d)


def in_bboxes(lat: pd.Series, lon: pd.Series, bboxes: list) -> pd.Series:
    """Masque booléen : point dans au moins une bounding box [[lat0,lon0],[lat1,lon1]]."""
    mask = pd.Series(False, index=lat.index)
    for (la0, lo0), (la1, lo1) in bboxes:
        mask |= lat.between(min(la0, la1), max(la0, la1)) & lon.between(min(lo0, lo1), max(lo0, lo1))
    return mask


def grid_cell(values, resolution: float):
    """Centre de la cellule de grille contenant la valeur (même règle qu'en SQL)."""
    v = np.asarray(values, dtype=float)
    return np.round(np.floor(v / resolution) * resolution + resolution / 2, 6)


def nearest_point(lat, lon, ref_lat, ref_lon) -> tuple[np.ndarray, np.ndarray]:
    """Indice et distance (km) du point de référence le plus proche de chaque point.

    Calcul par blocs pour limiter la mémoire (N points x M références).
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    ref_lat = np.asarray(ref_lat, dtype=float)
    ref_lon = np.asarray(ref_lon, dtype=float)
    idx = np.empty(len(lat), dtype=int)
    dist = np.empty(len(lat), dtype=float)
    block = max(1, 2_000_000 // max(len(ref_lat), 1))
    for start in range(0, len(lat), block):
        sl = slice(start, start + block)
        d = haversine_km(lat[sl, None], lon[sl, None], ref_lat[None, :], ref_lon[None, :])
        idx[sl] = d.argmin(axis=1)
        dist[sl] = d[np.arange(d.shape[0]), idx[sl]]
    return idx, dist

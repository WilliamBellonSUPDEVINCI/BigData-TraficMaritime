"""Indicateurs de trafic portuaire. Équivalent SQL : ``sql/07_indicateurs.sql``."""
from __future__ import annotations

import pandas as pd

from src.utils.geo import grid_cell


def kpi_port_daily(escales: pd.DataFrame) -> pd.DataFrame:
    """Escales, navires distincts, durée et attente moyennes par port et par jour."""
    e = escales.assign(day=escales["arrival_ts"].dt.date)
    return e.groupby(["port_id", "port_name", "day"]).agg(
        n_escales=("escale_id", "size"), n_navires=("mmsi", "nunique"),
        duree_moy_h=("duration_h", "mean"), attente_moy_h=("wait_h", "mean"),
    ).reset_index().round(3)


def kpi_port_hourly(pos: pd.DataFrame, escales: pd.DataFrame) -> pd.DataFrame:
    """Navires présents dans chaque port et arrivées, par heure."""
    p = pos.loc[pos["in_port"], ["port_id", "mmsi", "ts"]].assign(hour=lambda d: d["ts"].dt.floor("h"))
    present = p.groupby(["port_id", "hour"])["mmsi"].nunique().rename("n_navires_presents")
    arr = escales.assign(hour=escales["arrival_ts"].dt.floor("h")) \
        .groupby(["port_id", "hour"]).size().rename("n_arrivees")
    out = pd.concat([present, arr], axis=1).fillna(0).reset_index()
    out["heure"] = out["hour"].dt.hour
    out["jour_semaine"] = out["hour"].dt.dayofweek
    return out.astype({"n_navires_presents": "int64", "n_arrivees": "int64"})


def kpi_speed_by_type(pos: pd.DataFrame, moving_thr: float) -> pd.DataFrame:
    """Vitesse (SOG) des navires en mouvement par catégorie."""
    m = pos[pos["sog"] >= moving_thr]
    return m.groupby("ship_category")["sog"].agg(
        n_points="size", vitesse_moy_kn="mean", vitesse_mediane_kn="median",
        vitesse_p90_kn=lambda s: s.quantile(0.9),
    ).reset_index().round(3)


def kpi_density_grid(pos: pd.DataFrame, resolution: float) -> pd.DataFrame:
    """Densité de trafic : points et navires distincts par cellule de grille."""
    g = pos.assign(cell_lat=grid_cell(pos["lat"], resolution), cell_lon=grid_cell(pos["lon"], resolution))
    return g.groupby(["cell_lat", "cell_lon"]).agg(
        n_points=("mmsi", "size"), n_navires=("mmsi", "nunique")).reset_index()


def kpi_eta(escales: pd.DataFrame) -> pd.DataFrame:
    """Écart entre ETA déclarée et arrivée réelle, par port."""
    e = escales.dropna(subset=["eta_gap_h"])
    return e.groupby(["port_id", "port_name"])["eta_gap_h"].agg(
        n_escales="size", ecart_moy_h="mean", ecart_abs_moy_h=lambda s: s.abs().mean(),
        ecart_median_h="median").reset_index().round(3)

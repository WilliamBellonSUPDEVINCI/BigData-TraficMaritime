"""Référentiel des ports : World Port Index (NGA) avec repli sur un CSV versionné.

Le fichier versionné ``data/reference/ports.csv`` contient les ports de la
zone (code UN/LOCODE, coordonnées, taille WPI, rayon « dans le port »).
Les coordonnées ont été vérifiées par rapport aux zones d'arrêt détectées
dans les données AIS (clustering DBSCAN, notebook 04).
"""
from __future__ import annotations

import io
import logging
from pathlib import Path

import pandas as pd

from src.config import ROOT
from src.utils.geo import in_bboxes, nearest_point
from src.utils.retry import http_get

log = logging.getLogger(__name__)

PORT_COLUMNS = ["port_id", "port_name", "country", "lat", "lon", "harbor_size", "radius_km", "source"]
_WPI_SIZE_RADIUS_KM = {"V": 2.0, "S": 3.0, "M": 4.0, "L": 6.0}


def load_local_reference(cfg: dict) -> pd.DataFrame:
    """Lit le référentiel versionné."""
    df = pd.read_csv(ROOT / cfg["ports"]["local_reference"])
    df["source"] = df.get("source", "reference_csv")
    df["radius_km"] = df["radius_km"].fillna(cfg["ports"]["default_port_radius_km"])
    return df[PORT_COLUMNS]


def fetch_wpi(cfg: dict, bboxes: list, timeout: float = 60) -> pd.DataFrame:
    """Télécharge le World Port Index (Pub. 150) et le filtre sur la zone."""
    resp = http_get(cfg["ports"]["wpi_url"], timeout=timeout)
    wpi = pd.read_csv(io.StringIO(resp.text))
    cols = {c.lower(): c for c in wpi.columns}
    pick = lambda *names: next(cols[n] for n in names if n in cols)  # noqa: E731
    df = pd.DataFrame({
        "port_id": wpi[pick("un/locode")].fillna("").str.replace(" ", "", regex=False),
        "port_name": wpi[pick("main port name")],
        "country": wpi[pick("country code")],
        "lat": pd.to_numeric(wpi[pick("latitude")], errors="coerce"),
        "lon": pd.to_numeric(wpi[pick("longitude")], errors="coerce"),
        "harbor_size": wpi[pick("harbor size")].astype(str).str[0],
    }).dropna(subset=["lat", "lon"])
    df = df[in_bboxes(df["lat"], df["lon"], bboxes)]
    df = df[df["harbor_size"].isin(cfg["ports"]["wpi_min_sizes"])].copy()
    df["port_id"] = df["port_id"].where(df["port_id"] != "", "WPI" + df.index.astype(str))
    df["radius_km"] = df["harbor_size"].map(_WPI_SIZE_RADIUS_KM).fillna(
        cfg["ports"]["default_port_radius_km"])
    df["source"] = "wpi"
    return df[PORT_COLUMNS].reset_index(drop=True)


def load_ports(cfg: dict, bboxes: list, use_wpi: bool | None = None) -> pd.DataFrame:
    """Référentiel final : ports locaux (rayons calibrés) + ports WPI manquants.

    Un port WPI situé à moins de 5 km d'un port local est ignoré (doublon).
    """
    local = load_local_reference(cfg)
    local = local[in_bboxes(local["lat"], local["lon"], bboxes)]
    use_wpi = cfg["ports"]["merge_wpi"] if use_wpi is None else use_wpi
    if not use_wpi:
        return local.reset_index(drop=True)
    try:
        wpi = fetch_wpi(cfg, bboxes)
        _, dist = nearest_point(wpi["lat"], wpi["lon"], local["lat"], local["lon"])
        extra = wpi[~wpi["port_id"].isin(local["port_id"]) & (dist > 5.0)]
        log.info("WPI : %s ports dans la zone, %s ajoutés", len(wpi), len(extra))
        return pd.concat([local, extra], ignore_index=True)
    except Exception as exc:
        log.warning("World Port Index indisponible (%s) : référentiel local seul", exc)
        return local.reset_index(drop=True)


def save_ports(df: pd.DataFrame, path: Path) -> None:
    """Sauvegarde du référentiel (utile pour documenter la version utilisée)."""
    df.to_csv(path, index=False)

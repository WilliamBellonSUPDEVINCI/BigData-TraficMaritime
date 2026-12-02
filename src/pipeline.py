"""Orchestration de l'étape 2 (traitement).

* Mode BigQuery (sandbox / billing) : exécution des scripts SQL numérotés de
  ``sql/`` dans l'ordre, avec des paramètres de requête typés issus de la
  configuration (aucun seuil codé en dur dans le SQL).
* Mode local (fallback) : mêmes étapes avec les fonctions pandas de
  ``src/transform``.

Les deux chemins produisent les mêmes tables (mêmes noms, mêmes colonnes).
"""
from __future__ import annotations

import logging
import re
from datetime import date
from pathlib import Path

import pandas as pd

from src.config import ROOT, zone
from src.extract.aisstream_client import POSITION_COLUMNS, STATIC_COLUMNS
from src.extract.batch_downloader import RAW_HIST_COLUMNS
from src.transform import cleaning, enrichment, features, indicators, port_calls, quality, trajectories
from src.transform.ais_codes import build_reference_codes
from src.utils.bq_client import Warehouse
from src.utils.load_log import LOG_TABLE

log = logging.getLogger(__name__)
TECH = ["_source", "_ingested_at", "_ingest_date", "_run_id"]
DQ_SQL = "09_controles_qualite.sql"


# --------------------------------------------------------------------------- #
# Paramètres
# --------------------------------------------------------------------------- #
def data_date_range(wh: Warehouse) -> tuple[date, date]:
    """Période couverte par les chargements réussis (journal ``_load_log``)."""
    df = wh.read("raw", LOG_TABLE, columns=["min_ts", "max_ts", "status", "target_table"],
                 filters=[("status", "=", "OK")])
    df = df[df["target_table"].isin(["positions_hist", "positions_live"])].dropna(subset=["min_ts"])
    if df.empty:
        raise RuntimeError("Aucun chargement de positions trouvé : exécuter les notebooks 01a/01b")
    return pd.Timestamp(df["min_ts"].min()).date(), pd.Timestamp(df["max_ts"].max()).date()


def sql_params(cfg: dict, start: date, end: date, run_id: str) -> dict:
    """Paramètres des scripts SQL (dates de partition + seuils de la configuration)."""
    c, t, s, p = cfg["cleaning"], cfg["trajectories"], cfg["stops"], cfg["ports"]
    e, ec = cfg["ml"]["eta"], cfg["eta_check"]
    return {
        "start_date": start, "end_date": end, "run_id": run_id,
        "test_mmsi": [int(x) for x in c["test_mmsi"]],
        "invalid_lat": float(c["invalid_lat"]), "invalid_lon": float(c["invalid_lon"]),
        "invalid_sog": float(c["invalid_sog"]), "invalid_cog": float(c["invalid_cog"]),
        "invalid_heading": float(c["invalid_heading"]), "max_sog_kn": float(c["max_sog_kn"]),
        "max_implied_speed_kn": float(c["max_implied_speed_kn"]),
        "resample_s": int(cfg["batch"]["resample_seconds"]),
        "gap_new_segment_min": float(t["gap_new_segment_min"]),
        "dark_period_min_h": float(t["dark_period_min_h"]),
        "stop_speed_kn": float(s["speed_threshold_kn"]),
        "stop_min_duration_min": float(s["min_duration_min"]),
        "stop_max_gap_min": float(s["max_gap_inside_stop_min"]),
        "merge_gap_min": float(s["merge_gap_min"]), "wait_link_max_h": float(s["wait_link_max_h"]),
        "anchorage_radius_km": float(p["anchorage_radius_km"]),
        "approach_radius_km": float(p["approach_radius_km"]),
        "eta_lookback_h": float(ec["lookback_h"]), "eta_min_lead_h": float(ec["min_lead_h"]),
        "eta_max_abs_gap_h": float(ec["max_abs_gap_h"]),
        "sample_every_min": int(e["sample_every_min"]),
        "max_hours_before_arrival": float(e["max_hours_before_arrival"]),
        "min_minutes_before_arrival": float(e["min_minutes_before_arrival"]),
        "grid_res": float(cfg["zone"]["grid_resolution_deg"]),
        "weather_res": float(cfg["zone"]["weather_grid_resolution_deg"]),
    }


def used_params(sql: str, params: dict) -> dict:
    """Ne garde que les paramètres réellement référencés (``@nom``) dans le script."""
    return {k: v for k, v in params.items() if re.search(rf"@{k}\b", sql)}


def sql_files(cfg: dict) -> list[Path]:
    """Scripts SQL de transformation, triés par numéro (hors contrôles qualité)."""
    files = sorted((ROOT / cfg["paths"]["sql_dir"]).glob("[0-9][0-9]_*.sql"))
    return [f for f in files if f.name != DQ_SQL]


# --------------------------------------------------------------------------- #
# Exécution
# --------------------------------------------------------------------------- #
def load_reference_codes(wh: Warehouse) -> int:
    """Charge la table de décodage AIS ``ais_clean.ref_codes``."""
    return wh.write(build_reference_codes(), "clean", "ref_codes", how="replace")


def run_processing(wh: Warehouse, cfg: dict, run_id: str) -> pd.DataFrame:
    """Exécute toute l'étape 2 et renvoie les résultats des contrôles qualité."""
    start, end = data_date_range(wh)
    log.info("Traitement %s → %s (mode %s)", start, end, wh.mode)
    load_reference_codes(wh)
    if wh.is_bigquery:
        dq = _run_bigquery(wh, cfg, start, end, run_id)
    else:
        dq = _run_local(wh, cfg, run_id)
    wh.write(dq, "clean", "_dq_results", how="append")
    return dq


def _run_bigquery(wh: Warehouse, cfg: dict, start: date, end: date, run_id: str) -> pd.DataFrame:
    params = sql_params(cfg, start, end, run_id)
    for f in sql_files(cfg):
        sql = wh.render_sql(f.read_text(encoding="utf-8"))
        n_bytes = wh.execute(sql, used_params(sql, params))
        log.info("%s : %.1f Mo traités", f.name, n_bytes / 1e6)
    dq_sql = wh.render_sql((ROOT / cfg["paths"]["sql_dir"] / DQ_SQL).read_text(encoding="utf-8"))
    return wh.query(dq_sql, params=used_params(dq_sql, params))


def _read_optional(wh: Warehouse, ds: str, table: str, columns: list[str]) -> pd.DataFrame | None:
    return wh.read(ds, table, columns=columns) if wh.exists(ds, table) else None


def _run_local(wh: Warehouse, cfg: dict, run_id: str) -> pd.DataFrame:
    """Chemin pandas : mêmes étapes et mêmes tables que les scripts SQL."""
    hist = _read_optional(wh, "raw", "positions_hist", RAW_HIST_COLUMNS + TECH)
    live = _read_optional(wh, "raw", "positions_live", POSITION_COLUMNS + TECH)
    static = _read_optional(wh, "raw", "ship_static", STATIC_COLUMNS + TECH)
    ports = wh.read("raw", "ports")
    weather = _read_optional(wh, "raw", "weather_hourly",
                             ["time", "cell_lat", "cell_lon", "wave_height_m", "wind_speed_kn"])

    # 01 — harmonisation
    stg = cleaning.harmonize_positions(hist, live)
    decl = cleaning.harmonize_declarations(hist, static)
    wh.write(decl, "clean", "navires_declarations", how="replace")
    # 02 — nettoyage
    flagged = cleaning.flag_rejections(stg, cfg["cleaning"], cfg["batch"]["resample_seconds"])
    wh.write(flagged[["mmsi", "ts", "position_date", "_source", "reject_reason"]],
             "clean", "_positions_flagged", how="replace")
    clean = flagged[flagged["reject_reason"].isna()].drop(columns="reject_reason")
    # 03 — navires
    vessels = enrichment.build_vessels(decl)
    wh.write(vessels, "clean", "navires", how="replace")
    # 04 — enrichissement + segmentation
    pos = enrichment.enrich_positions(clean, vessels, ports, weather, cfg)
    wh.write(pos, "clean", "positions", how="replace")
    # 05 — trajectoires et silences AIS
    traj = trajectories.build_trajectories(pos)
    dark = trajectories.detect_dark_periods(pos, cfg["trajectories"]["dark_period_min_h"])
    wh.write(traj, "clean", "trajectoires", how="replace")
    wh.write(dark, "clean", "silences_ais", how="replace")
    # 06 — arrêts, escales, mouillages
    stops = port_calls.detect_stops(pos, ports, cfg)
    esc = port_calls.build_port_calls(stops, ports, decl, cfg)
    wh.write(stops, "clean", "arrets", how="replace")
    wh.write(esc, "clean", "escales", how="replace")
    # 07 — indicateurs
    thr = cfg["stops"]["speed_threshold_kn"]
    wh.write(indicators.kpi_port_daily(esc), "clean", "kpi_port_jour", how="replace")
    wh.write(indicators.kpi_port_hourly(pos, esc), "clean", "kpi_port_heure", how="replace")
    wh.write(indicators.kpi_speed_by_type(pos, thr), "clean", "kpi_vitesse_type", how="replace")
    wh.write(indicators.kpi_density_grid(pos, cfg["zone"]["grid_resolution_deg"]),
             "clean", "kpi_densite_grille", how="replace")
    wh.write(indicators.kpi_eta(esc), "clean", "kpi_eta", how="replace")
    # 08 — features ML
    wh.write(features.build_eta_features(pos, esc, stops, decl, ports, cfg), "ml", "features_eta", how="replace")
    wh.write(features.build_vessel_features(pos, esc, stops, dark, cfg), "ml", "features_navires", how="replace")
    wh.write(features.build_stop_points(pos, cfg), "ml", "features_arrets", how="replace")
    # 09 — contrôles qualité
    load_log = wh.read("raw", LOG_TABLE, columns=["run_id", "source", "target_table", "rows_loaded", "status"])
    return quality.run_quality_checks(flagged, pos, load_log, run_id)


def volumes(wh: Warehouse) -> pd.DataFrame:
    """Volumétrie par table (lue dans les métadonnées : aucun octet facturé)."""
    tables = [("raw", "positions_hist"), ("raw", "positions_live"), ("raw", "ship_static"),
              ("raw", "ports"), ("raw", "weather_hourly"), ("clean", "_positions_flagged"),
              ("clean", "positions"), ("clean", "navires"), ("clean", "navires_declarations"),
              ("clean", "trajectoires"), ("clean", "silences_ais"), ("clean", "arrets"),
              ("clean", "escales"), ("ml", "features_eta"), ("ml", "features_navires"),
              ("ml", "features_arrets"), ("ml", "predictions_eta"), ("ml", "clusters_zones"),
              ("ml", "clusters_navires"), ("ml", "anomalies")]
    return pd.DataFrame([{"table": f"{wh.dataset(d)}.{t}", "lignes": wh.count(d, t)}
                         for d, t in tables if wh.exists(d, t)])


def active_zone(cfg: dict) -> dict:
    """Raccourci vers la zone active (utilisé par les notebooks)."""
    return zone(cfg)

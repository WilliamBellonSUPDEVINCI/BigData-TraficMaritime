"""Harmonisation des sources et nettoyage spécifique à l'AIS.

Équivalents SQL : ``sql/01_harmonisation.sql`` et ``sql/02_nettoyage.sql``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.transform.ais_codes import decode_nav_status, decode_ship_type
from src.utils.geo import KM_PER_NM, haversine_km

STG_COLUMNS = ["ts", "position_date", "mmsi", "lat", "lon", "sog", "cog", "heading",
               "nav_status_code", "_source", "_ingested_at", "_ingest_date", "_run_id"]
DECL_COLUMNS = ["ts", "mmsi", "name", "imo", "callsign", "ship_category", "length",
                "width", "draught", "destination", "eta_declared", "_source"]
TECH = ["_source", "_ingested_at", "_ingest_date", "_run_id"]

# Ordre d'application des règles de rejet (la première qui s'applique l'emporte).
REJECT_RULES = ["invalid_mmsi", "invalid_position", "duplicate", "resampled", "speed_jump"]


# --------------------------------------------------------------------------- #
# 01 — Harmonisation
# --------------------------------------------------------------------------- #
def parse_eta(raw: pd.Series) -> pd.Series:
    """ETA texte ``jj/mm/aaaa HH:MM:SS`` → Timestamp UTC (NaT si invalide)."""
    return pd.to_datetime(raw, format="%d/%m/%Y %H:%M:%S", errors="coerce", utc=True)


def harmonize_positions(hist: pd.DataFrame | None, live: pd.DataFrame | None) -> pd.DataFrame:
    """Union historique + temps réel vers le schéma commun des positions."""
    frames = []
    for df in (hist, live):
        if df is None or df.empty:
            continue
        out = df.copy()
        out["nav_status_code"] = out["nav_status_raw"].map(decode_nav_status).astype("int64")
        for col in ("lat", "lon", "sog", "cog", "heading"):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        out["mmsi"] = out["mmsi"].astype("int64")
        out["ts"] = pd.to_datetime(out["ts"], utc=True)
        frames.append(out[STG_COLUMNS])
    if not frames:
        return pd.DataFrame(columns=STG_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def harmonize_declarations(hist: pd.DataFrame | None, static: pd.DataFrame | None) -> pd.DataFrame:
    """Chronologie des déclarations statiques (nom, type, tirant d'eau, ETA...).

    Seuls les changements d'état sont conservés (première apparition de chaque
    combinaison de valeurs), ce qui réduit fortement le volume DMA où les
    champs statiques sont répétés sur chaque ligne.
    """
    frames = []
    for df in (hist, static):
        if df is None or df.empty:
            continue
        out = df.copy()
        out["ship_category"] = out["ship_type_raw"].map(decode_ship_type)
        out["eta_declared"] = parse_eta(out["eta_raw"])
        for col in ("name", "imo", "callsign", "destination"):
            s = out[col].astype("string").str.strip()
            out[col] = s.where(~s.str.lower().isin(["unknown", "undefined", ""]), pd.NA)
        out["mmsi"] = out["mmsi"].astype("int64")
        out["ts"] = pd.to_datetime(out["ts"], utc=True)
        frames.append(out[DECL_COLUMNS])
    if not frames:
        return pd.DataFrame(columns=DECL_COLUMNS)
    decl = pd.concat(frames, ignore_index=True)
    state_cols = ["mmsi", "name", "ship_category", "length", "width", "draught",
                  "destination", "eta_declared"]
    has_info = decl[["name", "length", "draught", "destination", "eta_declared"]].notna().any(axis=1) \
        | (decl["ship_category"] != "unknown")
    decl = decl[has_info].sort_values("ts", kind="stable")
    return decl.drop_duplicates(state_cols, keep="first").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 02 — Nettoyage
# --------------------------------------------------------------------------- #
def valid_mmsi(mmsi: pd.Series, test_codes: list[int]) -> pd.Series:
    """MMSI de navire valide : 9 chiffres, MID commençant par 2 à 7, hors codes de test."""
    m = pd.to_numeric(mmsi, errors="coerce")
    return m.between(200_000_000, 799_999_999) & ~m.isin(test_codes)


def null_unavailable(df: pd.DataFrame, c: dict) -> pd.DataFrame:
    """Remplace les valeurs AIS « non disponibles » par NULL (sans rejeter la ligne)."""
    out = df.copy()
    out.loc[(out["sog"] >= c["invalid_sog"] - 1e-6) | (out["sog"] > c["max_sog_kn"]) | (out["sog"] < 0), "sog"] = np.nan
    out.loc[(out["cog"] >= c["invalid_cog"]) | (out["cog"] < 0), "cog"] = np.nan
    out.loc[(out["heading"] >= c["invalid_heading"]) | (out["heading"] > 359), "heading"] = np.nan
    return out


def implied_speed_kn(lat1, lon1, ts1, lat2, lon2, ts2) -> np.ndarray:
    """Vitesse implicite (nœuds) entre deux positions horodatées."""
    dist_nm = haversine_km(lat1, lon1, lat2, lon2) / KM_PER_NM
    dt_h = (pd.Series(ts2).values - pd.Series(ts1).values) / np.timedelta64(1, "h")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(dt_h > 0, dist_nm / dt_h, np.nan)


def flag_speed_jumps(df: pd.DataFrame, max_kn: float) -> pd.Series:
    """Point aberrant : vitesse implicite > seuil depuis le point précédent ET vers le suivant.

    Exiger les deux arêtes évite de rejeter le point sain qui suit un point
    aberrant. Pour le premier/dernier point d'un navire, une seule arête suffit.
    """
    d = df.sort_values(["mmsi", "ts"], kind="stable")
    g = d.groupby("mmsi", sort=False)
    prev_lat, prev_lon, prev_ts = g["lat"].shift(), g["lon"].shift(), g["ts"].shift()
    next_lat, next_lon, next_ts = g["lat"].shift(-1), g["lon"].shift(-1), g["ts"].shift(-1)
    v_prev = pd.Series(implied_speed_kn(prev_lat, prev_lon, prev_ts, d["lat"], d["lon"], d["ts"]), index=d.index)
    v_next = pd.Series(implied_speed_kn(d["lat"], d["lon"], d["ts"], next_lat, next_lon, next_ts), index=d.index)
    jump = ((v_prev > max_kn) & (v_next > max_kn)) \
        | ((v_prev > max_kn) & v_next.isna()) \
        | (v_prev.isna() & (v_next > max_kn))
    return jump.reindex(df.index).fillna(False)


def flag_rejections(stg: pd.DataFrame, cleaning_cfg: dict, resample_s: int = 60) -> pd.DataFrame:
    """Ajoute ``reject_reason`` (NULL = ligne conservée) selon les règles ordonnées."""
    c = cleaning_cfg
    df = null_unavailable(stg, c).sort_values(["mmsi", "ts", "_ingested_at"], kind="stable")
    df = df.reset_index(drop=True)
    reason = pd.Series(pd.NA, index=df.index, dtype="object")

    bad_mmsi = ~valid_mmsi(df["mmsi"], c["test_mmsi"])
    reason[bad_mmsi] = "invalid_mmsi"

    bad_pos = (df["lat"] >= c["invalid_lat"]) | (df["lat"] < -90) \
        | (df["lon"] >= c["invalid_lon"]) | (df["lon"] < -180) | df["lat"].isna() | df["lon"].isna()
    reason[reason.isna() & bad_pos] = "invalid_position"

    alive = reason.isna()
    dup = df[alive].duplicated(["mmsi", "ts"], keep="first")
    reason[dup[dup].index] = "duplicate"

    alive = reason.isna()
    bucket = df.loc[alive, "ts"].dt.floor(f"{resample_s}s")
    res = df.loc[alive, ["mmsi"]].assign(b=bucket).duplicated(["mmsi", "b"], keep="first")
    reason[res[res].index] = "resampled"

    alive = reason.isna()
    jumps = flag_speed_jumps(df[alive], c["max_implied_speed_kn"])
    reason[jumps[jumps].index] = "speed_jump"

    df["reject_reason"] = reason
    return df


def rejection_summary(flagged: pd.DataFrame) -> pd.DataFrame:
    """Nombre et pourcentage de lignes rejetées par règle."""
    total = len(flagged)
    counts = flagged["reject_reason"].fillna("kept").value_counts()
    out = counts.rename_axis("rule").reset_index(name="n_rows")
    out["pct"] = (100 * out["n_rows"] / max(total, 1)).round(3)
    return out

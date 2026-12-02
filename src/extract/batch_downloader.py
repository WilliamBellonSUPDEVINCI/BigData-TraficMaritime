"""Batch layer : fichiers AIS quotidiens DMA (Danemark) ou NOAA (USA).

Un fichier DMA quotidien pèse environ 550 Mo zippé / 2,8 Go décompressé
(~15 millions de lignes). Pour tenir dans la RAM de Colab, chaque fichier est
lu **en morceaux** directement dans le zip et, morceau par morceau :

1. normalisé vers le schéma brut commun (noms de colonnes snake_case) ;
2. filtré sur la zone d'étude (bounding boxes) et sur les navires (classes A/B) ;
3. sous-échantillonné à une position par minute et par navire.

Le filtrage par type de navire se fait ensuite au niveau du MMSI, car la DMA
ne renseigne le type que sur une partie des lignes d'un même navire.
"""
from __future__ import annotations

import io
import logging
import zipfile
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from src.transform.ais_codes import decode_ship_type
from src.utils.geo import in_bboxes
from src.utils.retry import http_get

log = logging.getLogger(__name__)

# Schéma brut commun des positions historiques (ais_raw.positions_hist).
RAW_HIST_COLUMNS = [
    "ts", "position_date", "mmsi", "lat", "lon", "sog", "cog", "heading", "rot",
    "nav_status_raw", "ship_type_raw", "name", "imo", "callsign", "length",
    "width", "draught", "destination", "eta_raw", "mobile_type",
]

DMA_RENAME = {
    "# Timestamp": "ts", "Type of mobile": "mobile_type", "MMSI": "mmsi",
    "Latitude": "lat", "Longitude": "lon", "Navigational status": "nav_status_raw",
    "ROT": "rot", "SOG": "sog", "COG": "cog", "Heading": "heading", "IMO": "imo",
    "Callsign": "callsign", "Name": "name", "Ship type": "ship_type_raw",
    "Width": "width", "Length": "length", "Draught": "draught",
    "Destination": "destination", "ETA": "eta_raw",
}
NOAA_RENAME = {
    "MMSI": "mmsi", "BaseDateTime": "ts", "LAT": "lat", "LON": "lon", "SOG": "sog",
    "COG": "cog", "Heading": "heading", "VesselName": "name", "IMO": "imo",
    "CallSign": "callsign", "VesselType": "ship_type_raw", "Status": "nav_status_raw",
    "Length": "length", "Width": "width", "Draft": "draught",
    "TransceiverClass": "mobile_type",
}
_UNKNOWN_TEXT = {"unknown", "undefined", "", "nan", "none"}


@dataclass
class DayStats:
    """Volumétrie d'un fichier quotidien (avant / après chaque filtre)."""

    day: str
    rows_read: int = 0
    rows_in_zone: int = 0
    rows_resampled: int = 0
    rows_kept: int = 0
    vessels_kept: int = 0
    categories: dict = field(default_factory=dict)


def date_range(start: str, n_days: int) -> list[date]:
    """Liste des jours à charger."""
    d0 = date.fromisoformat(start)
    return [d0 + timedelta(days=i) for i in range(n_days)]


def candidate_urls(source_cfg: dict, day: date) -> list[str]:
    """URLs candidates d'un fichier quotidien (gabarits de la configuration)."""
    fields = {"base": source_cfg["base_url"].rstrip("/"), "y": day.year,
              "d": day.isoformat(), "d_us": day.strftime("%Y_%m_%d")}
    return [t.format(**fields) for t in source_cfg["url_templates"]]


def download_day(source_cfg: dict, day: date, dest_dir: Path, timeout: float = 120) -> Path:
    """Télécharge le zip d'un jour (cache local : pas de re-téléchargement)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in candidate_urls(source_cfg, day):
        target = dest_dir / url.rsplit("/", 1)[-1]
        if target.exists() and target.stat().st_size > 0:
            log.info("Cache : %s déjà téléchargé", target.name)
            return target
        try:
            with http_get(url, timeout=timeout, stream=True) as resp:
                tmp = target.with_suffix(".part")
                with open(tmp, "wb") as fh:
                    for block in resp.iter_content(chunk_size=8 * 2 ** 20):
                        fh.write(block)
                tmp.replace(target)
            log.info("Téléchargé : %s (%.0f Mo)", target.name, target.stat().st_size / 1e6)
            return target
        except Exception as exc:
            errors.append(f"{url} → {exc}")
    raise FileNotFoundError("Aucune URL valide pour %s : %s" % (day, " | ".join(errors)))


def iter_csv_chunks(zip_path: Path, chunksize: int) -> Iterator[pd.DataFrame]:
    """Lit le CSV contenu dans le zip par morceaux (sans tout décompresser)."""
    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        with zf.open(member) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
            yield from pd.read_csv(text, chunksize=chunksize, dtype=str,
                                   keep_default_na=False, na_values=[""])


def _to_float(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def normalize_chunk(chunk: pd.DataFrame, source: str) -> pd.DataFrame:
    """Renomme et type un morceau DMA/NOAA vers le schéma brut commun."""
    if source == "dma":
        df = chunk.rename(columns=DMA_RENAME)
        df["ts"] = pd.to_datetime(df["ts"], format="%d/%m/%Y %H:%M:%S", errors="coerce", utc=True)
    elif source == "noaa":
        df = chunk.rename(columns=NOAA_RENAME)
        df["ts"] = pd.to_datetime(df["ts"], errors="coerce", utc=True)
        for col in ("destination", "eta_raw"):
            df[col] = None
    else:
        raise ValueError(f"Source batch inconnue : {source}")
    for col in RAW_HIST_COLUMNS:
        if col not in df.columns:
            df[col] = None
    for col in ("lat", "lon", "sog", "cog", "heading", "rot", "length", "width", "draught"):
        df[col] = _to_float(df[col])
    df["mmsi"] = pd.to_numeric(df["mmsi"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["ts", "mmsi", "lat", "lon"])
    df["position_date"] = df["ts"].dt.date
    for col in ("nav_status_raw", "ship_type_raw", "name", "imo", "callsign",
                "destination", "eta_raw", "mobile_type"):
        df[col] = df[col].astype("string")
    return df[RAW_HIST_COLUMNS]


def resample_per_minute(df: pd.DataFrame, seconds: int = 60) -> pd.DataFrame:
    """Garde la première position de chaque navire dans chaque fenêtre de ``seconds``."""
    if df.empty:
        return df
    bucket = df["ts"].dt.floor(f"{seconds}s")
    out = df.assign(_bucket=bucket).sort_values(["mmsi", "ts"], kind="stable")
    return out.drop_duplicates(["mmsi", "_bucket"], keep="first").drop(columns="_bucket")


def vessel_categories(df: pd.DataFrame) -> pd.Series:
    """Catégorie la plus fréquente (hors inconnu) par MMSI."""
    known = df.loc[~df["ship_type_raw"].fillna("").str.lower().isin(_UNKNOWN_TEXT),
                   ["mmsi", "ship_type_raw"]]
    if known.empty:
        return pd.Series(dtype="object")
    cats = known.assign(category=known["ship_type_raw"].map(decode_ship_type))
    cats = cats[cats["category"] != "unknown"]
    return cats.groupby("mmsi")["category"].agg(lambda s: s.value_counts().index[0])


def process_day(zip_path: Path, source: str, bboxes: list, categories: list[str],
                chunksize: int = 1_000_000, resample_s: int = 60,
                keep_unknown: bool = False, max_chunks: int | None = None) -> tuple[pd.DataFrame, DayStats]:
    """Filtre et sous-échantillonne un fichier quotidien, morceau par morceau."""
    stats = DayStats(day=zip_path.stem)
    parts: list[pd.DataFrame] = []
    for i, chunk in enumerate(iter_csv_chunks(zip_path, chunksize)):
        if max_chunks is not None and i >= max_chunks:
            break
        stats.rows_read += len(chunk)
        df = normalize_chunk(chunk, source)
        if source == "dma":
            df = df[df["mobile_type"].isin(["Class A", "Class B"])]
        df = df[in_bboxes(df["lat"], df["lon"], bboxes)]
        stats.rows_in_zone += len(df)
        parts.append(resample_per_minute(df, resample_s))
        log.info("%s : morceau %s, %s lignes lues, %s conservées", stats.day, i + 1,
                 stats.rows_read, sum(len(p) for p in parts))
    if not parts:
        return pd.DataFrame(columns=RAW_HIST_COLUMNS), stats
    day_df = resample_per_minute(pd.concat(parts, ignore_index=True), resample_s)
    stats.rows_resampled = len(day_df)
    cats = vessel_categories(day_df)
    day_df["_category"] = day_df["mmsi"].map(cats).fillna("unknown")
    allowed = set(categories) | ({"unknown"} if keep_unknown else set())
    day_df = day_df[day_df["_category"].isin(allowed)]
    stats.categories = day_df.groupby("_category")["mmsi"].nunique().to_dict()
    day_df = day_df.drop(columns="_category").reset_index(drop=True)
    stats.rows_kept = len(day_df)
    stats.vessels_kept = int(day_df["mmsi"].nunique())
    return day_df, stats


def stats_frame(all_stats: list[DayStats]) -> pd.DataFrame:
    """Tableau de volumétrie par jour (pour le README)."""
    return pd.DataFrame([{k: v for k, v in vars(s).items() if k != "categories"}
                         for s in all_stats]).assign(
        reduction_pct=lambda d: np.round(100 * (1 - d["rows_kept"] / d["rows_read"].clip(lower=1)), 2))

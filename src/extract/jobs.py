"""Tâches d'extraction appelées par les notebooks 01a et 01b.

Chaque tâche : extrait → ajoute les colonnes techniques (``_source``,
``_ingested_at``, ``_ingest_date``, ``_run_id``) → écrit un parquet local →
charge dans ``ais_raw`` par *load job* → journalise dans ``ais_raw._load_log``
(watermark = dernier horodatage chargé).
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import ROOT, get_secret, zone
from src.extract import aisstream_client as ais
from src.extract import batch_downloader as bd
from src.extract.open_meteo import fetch_weather
from src.extract.ports import load_ports
from src.utils.bq_client import Warehouse
from src.utils.load_log import add_technical_columns, get_watermark, record_load

log = logging.getLogger(__name__)

FLOAT_COLS = ["lat", "lon", "sog", "cog", "heading", "rot", "length", "width", "draught",
              "dim_a", "dim_b", "dim_c", "dim_d"]
STRING_COLS = ["nav_status_raw", "ship_type_raw", "name", "imo", "callsign", "destination",
               "eta_raw", "mobile_type", "ship_name"]


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Types stables d'un chargement à l'autre (évite les conflits de schéma BigQuery)."""
    out = df.copy()
    for c in FLOAT_COLS:
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    for c in STRING_COLS:
        if c in out:
            out[c] = out[c].astype("string")
    if "mmsi" in out:
        out["mmsi"] = pd.to_numeric(out["mmsi"], errors="coerce").astype("int64")
    if "ts" in out:
        out["ts"] = pd.to_datetime(out["ts"], utc=True)
    if "position_date" in out:
        out["position_date"] = pd.to_datetime(out["position_date"]).dt.date
    return out


def _load(wh: Warehouse, df: pd.DataFrame, table: str, source: str, run_id: str,
          started: datetime, how: str = "append", keys: list[str] | None = None) -> int:
    df = add_technical_columns(coerce_types(df), source, run_id)
    n = wh.write(df, "raw", table, how=how, keys=keys)
    ts_col = "ts" if "ts" in df else ("time" if "time" in df else None)
    record_load(wh, run_id=run_id, source=source, table=table, rows=n,
                min_ts=df[ts_col].min() if ts_col and n else None,
                max_ts=df[ts_col].max() if ts_col and n else None, started_at=started)
    return n


# --------------------------------------------------------------------------- #
# Batch layer
# --------------------------------------------------------------------------- #
def run_batch(wh: Warehouse, cfg: dict, run_id: str, online: bool) -> pd.DataFrame:
    """Historique AIS : téléchargement DMA/NOAA (ou échantillon) → ais_raw.positions_hist."""
    z = zone(cfg)
    source = z["batch_source"]
    started = datetime.now(timezone.utc)
    if not online:
        path = ROOT / cfg["paths"]["sample_dir"] / "dma_positions_sample.parquet"
        df = pd.read_parquet(path)
        stats = json.loads((path.parent / "sample_stats.json").read_text(encoding="utf-8"))
        n = _load(wh, df, "positions_hist", f"{source}_sample", run_id, started, how="upsert")
        return pd.DataFrame([{"day": stats["source_file"], "rows_read": stats["rows_read"],
                              "rows_in_zone": stats["rows_in_zone_class_ab"], "rows_kept": n,
                              "vessels_kept": stats["hist_vessels"], "mode": "fallback (échantillon)"}])
    b = cfg["batch"]
    watermark = get_watermark(wh, source, "positions_hist")
    all_stats = []
    for day in bd.date_range(b["start_date"], b["n_days"]):
        if watermark is not None and pd.Timestamp(day, tz="UTC") + pd.Timedelta(days=1) <= watermark:
            log.info("%s déjà chargé (watermark %s) : ignoré", day, watermark)
            continue
        zip_path = bd.download_day(b["sources"][source], day, ROOT / b["download_dir"], b["timeout_s"])
        df, st = bd.process_day(zip_path, source, z["bounding_boxes"], b["ship_categories"],
                                b["chunksize"], b["resample_seconds"], b["keep_unknown_type"])
        _load(wh, df, "positions_hist", source, run_id, started)
        all_stats.append(st)
        if not b["keep_zip_after_processing"]:
            zip_path.unlink(missing_ok=True)
    return bd.stats_frame(all_stats) if all_stats else pd.DataFrame()


def run_reference(wh: Warehouse, cfg: dict, run_id: str, online: dict) -> dict[str, int]:
    """Référentiel des ports et météo marine horaire → ais_raw.ports / ais_raw.weather_hourly."""
    z = zone(cfg)
    started = datetime.now(timezone.utc)
    use_wpi = bool(cfg["ports"]["merge_wpi"] and online.get("wpi"))
    ports = load_ports(cfg, z["bounding_boxes"], use_wpi=use_wpi)
    n_ports = wh.write(ports.assign(_run_id=run_id), "raw", "ports", how="replace")

    sample_weather = ROOT / cfg["paths"]["sample_dir"] / "weather_sample.parquet"
    if online.get("open_meteo") and online.get("batch"):
        start = cfg["batch"]["start_date"]
        end = (pd.Timestamp(start) + pd.Timedelta(days=cfg["batch"]["n_days"] - 1)).date().isoformat()
        weather, src = fetch_weather(cfg, z["bounding_boxes"], start, end), "open_meteo"
    else:
        weather, src = pd.read_parquet(sample_weather), "open_meteo_sample"
    n_w = _load(wh, weather, "weather_hourly", src, run_id, started, how="upsert",
                keys=["time", "cell_lat", "cell_lon"])
    return {"ports": n_ports, "weather_hourly": n_w}


# --------------------------------------------------------------------------- #
# Speed layer
# --------------------------------------------------------------------------- #
class LiveSink:
    """Callback de vidage du tampon : parquet local puis load job BigQuery."""

    def __init__(self, wh: Warehouse, cfg: dict, run_id: str, source: str, how: str = "append") -> None:
        self.wh, self.run_id, self.source, self.how = wh, run_id, source, how
        self.dir = ROOT / cfg["aisstream"]["staging_dir"]
        self.dir.mkdir(parents=True, exist_ok=True)
        self.started = datetime.now(timezone.utc)
        self.counts = {"positions_live": 0, "ship_static": 0}

    def __call__(self, pos: pd.DataFrame, static: pd.DataFrame) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        for df, table in ((pos, "positions_live"), (static, "ship_static")):
            if df.empty:
                continue
            coerce_types(df).to_parquet(self.dir / f"{table}_{stamp}.parquet", index=False)
            self.counts[table] += _load(self.wh, df, table, self.source, self.run_id, self.started,
                                        how=self.how)


async def run_live(wh: Warehouse, cfg: dict, run_id: str, online: bool,
                   on_message=None, minutes: float | None = None) -> tuple[ais.CaptureStats, dict]:
    """Capture AISStream bornée dans le temps (ou rejeu de l'échantillon en fallback)."""
    a = cfg["aisstream"]
    if not online:
        # rejeu idempotent : une ré-exécution ne duplique pas les messages
        sink = LiveSink(wh, cfg, run_id, "aisstream_sample", how="upsert")
        stats = ais.replay_sample(ROOT / cfg["paths"]["sample_dir"] / "aisstream_sample.jsonl.gz",
                                  sink, on_message=on_message)
        return stats, sink.counts
    sink = LiveSink(wh, cfg, run_id, "aisstream")
    sub = ais.build_subscription(get_secret("AISSTREAM_API_KEY"), zone(cfg)["bounding_boxes"],
                                 a["message_types"])
    stats = await ais.capture_stream(
        a["url"], sub, sink, duration_s=60 * (minutes or a["capture_minutes"]),
        flush_interval_s=a["flush_interval_s"], max_reconnects=a["max_reconnect_attempts"],
        backoff_initial_s=a["backoff_initial_s"], backoff_max_s=a["backoff_max_s"], on_message=on_message)
    return stats, sink.counts


def staging_files(cfg: dict) -> list[Path]:
    """Fichiers parquet des micro-batchs produits par le speed layer."""
    return sorted((ROOT / cfg["aisstream"]["staging_dir"]).glob("*.parquet"))

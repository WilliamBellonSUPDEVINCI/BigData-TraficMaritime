"""Journal des chargements et watermark (table ``ais_raw._load_log``)."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import pandas as pd

from src.utils.bq_client import Warehouse

log = logging.getLogger(__name__)
LOG_TABLE = "_load_log"


def add_technical_columns(df: pd.DataFrame, source: str, run_id: str) -> pd.DataFrame:
    """Ajoute ``_source``, ``_ingested_at``, ``_ingest_date`` et ``_run_id``."""
    now = pd.Timestamp(datetime.now(timezone.utc))
    out = df.copy()
    out["_source"] = source
    out["_ingested_at"] = now
    out["_ingest_date"] = now.date()
    out["_run_id"] = run_id
    return out


def record_load(wh: Warehouse, *, run_id: str, source: str, table: str, rows: int,
                min_ts: pd.Timestamp | None, max_ts: pd.Timestamp | None,
                started_at: datetime, status: str = "OK", detail: str = "") -> None:
    """Ajoute une ligne au journal des chargements (load job, jamais de DML)."""
    row = pd.DataFrame([{
        "run_id": run_id,
        "source": source,
        "target_table": table,
        "rows_loaded": int(rows),
        "min_ts": pd.Timestamp(min_ts) if min_ts is not None else pd.NaT,
        "max_ts": pd.Timestamp(max_ts) if max_ts is not None else pd.NaT,  # watermark
        "started_at": pd.Timestamp(started_at),
        "finished_at": pd.Timestamp(datetime.now(timezone.utc)),
        "warehouse_mode": wh.mode,
        "status": status,
        "detail": detail[:500],
    }])
    for c in ("min_ts", "max_ts"):
        row[c] = pd.to_datetime(row[c], utc=True)
    wh.write(row, "raw", LOG_TABLE, how="append")


def get_watermark(wh: Warehouse, source: str, table: str) -> pd.Timestamp | None:
    """Dernier horodatage chargé avec succès pour une source et une table."""
    if not wh.exists("raw", LOG_TABLE):
        return None
    df = wh.read("raw", LOG_TABLE, columns=["source", "target_table", "max_ts", "status"],
                 filters=[("source", "=", source), ("target_table", "=", table), ("status", "=", "OK")])
    if df.empty or df["max_ts"].isna().all():
        return None
    return pd.Timestamp(df["max_ts"].max())

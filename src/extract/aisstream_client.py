"""Client WebSocket AISStream.io (speed layer).

Protocole (https://aisstream.io/documentation) :

1. ouverture de ``wss://stream.aisstream.io/v0/stream`` ;
2. envoi **dans les 3 secondes** d'un message JSON d'abonnement
   ``{"APIKey", "BoundingBoxes", "FilterMessageTypes"}`` ;
3. réception continue de messages JSON (``PositionReport``, ``ShipStaticData``...).

Le flux est capturé pendant une durée bornée (sessions Colab limitées). Les
messages sont aplatis dans un tampon mémoire, vidé toutes les ``flush_interval_s``
secondes vers un fichier parquet puis un *load job* BigQuery (jamais de
streaming insert). Reconnexion automatique avec backoff exponentiel.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable, Iterable

import pandas as pd

from src.utils.retry import backoff_delay

log = logging.getLogger(__name__)

_TIME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(\.\d+)?")

POSITION_COLUMNS = ["ts", "position_date", "mmsi", "lat", "lon", "sog", "cog",
                    "heading", "rot", "nav_status_raw", "ship_name"]
STATIC_COLUMNS = ["ts", "mmsi", "name", "imo", "callsign", "ship_type_raw",
                  "dim_a", "dim_b", "dim_c", "dim_d", "length", "width",
                  "draught", "destination", "eta_raw"]


def build_subscription(api_key: str, bounding_boxes: list, message_types: list[str]) -> dict:
    """Message d'abonnement AISStream (BoundingBoxes au format [[lat, lon], [lat, lon]])."""
    return {
        "APIKey": api_key,
        "BoundingBoxes": bounding_boxes,
        "FilterMessageTypes": list(message_types),
    }


def parse_time_utc(value: str | None) -> pd.Timestamp | None:
    """Convertit ``"2025-02-20 10:15:30.123456789 +0000 UTC"`` en Timestamp UTC."""
    if not value:
        return None
    m = _TIME_RE.match(value)
    if not m:
        return None
    frac = (m.group(2) or "")[:7]  # microsecondes max
    return pd.Timestamp(m.group(1) + frac, tz="UTC")


def _eta_to_raw(eta: dict | None, ref: pd.Timestamp) -> str | None:
    """ETA AIS (mois/jour/heure/minute, sans année) → ``"jj/mm/aaaa HH:MM:SS"``.

    L'année est déduite de la date du message (ETA passée de plus de 6 mois
    → année suivante). Les valeurs « non disponibles » (mois 0, heure 24...)
    donnent ``None``.
    """
    if not eta:
        return None
    month, day = int(eta.get("Month", 0)), int(eta.get("Day", 0))
    hour, minute = int(eta.get("Hour", 24)), int(eta.get("Minute", 60))
    if not (1 <= month <= 12 and 1 <= day <= 31 and hour < 24 and minute < 60):
        return None
    year = ref.year + (1 if month < ref.month - 6 else 0)
    try:
        when = datetime(year, month, day, hour, minute)
    except ValueError:
        return None
    return when.strftime("%d/%m/%Y %H:%M:%S")


def parse_message(raw: str | bytes) -> tuple[str, dict] | None:
    """Aplatit un message AISStream en ligne tabulaire.

    Renvoie ``("position", ligne)`` ou ``("static", ligne)``, ou ``None`` pour
    un type non géré / un message invalide.
    """
    try:
        msg = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if "error" in msg:
        raise PermissionError(f"AISStream a refusé l'abonnement : {msg['error']}")
    mtype = msg.get("MessageType")
    meta = msg.get("MetaData", {}) or {}
    body = (msg.get("Message", {}) or {}).get(mtype, {}) or {}
    ts = parse_time_utc(meta.get("time_utc")) or pd.Timestamp(datetime.now(timezone.utc))
    mmsi = meta.get("MMSI") or body.get("UserID")
    if mmsi is None:
        return None
    if mtype == "PositionReport":
        return "position", {
            "ts": ts, "position_date": ts.date(), "mmsi": int(mmsi),
            "lat": body.get("Latitude", meta.get("latitude")),
            "lon": body.get("Longitude", meta.get("longitude")),
            "sog": body.get("Sog"), "cog": body.get("Cog"),
            "heading": body.get("TrueHeading"), "rot": body.get("RateOfTurn"),
            "nav_status_raw": str(body.get("NavigationalStatus", 15)),
            "ship_name": (meta.get("ShipName") or "").strip() or None,
        }
    if mtype == "ShipStaticData":
        dim = body.get("Dimension", {}) or {}
        a, b, c, d = (dim.get(k) for k in ("A", "B", "C", "D"))
        return "static", {
            "ts": ts, "mmsi": int(mmsi),
            "name": (body.get("Name") or "").strip() or None,
            "imo": str(body.get("ImoNumber")) if body.get("ImoNumber") else None,
            "callsign": (body.get("CallSign") or "").strip() or None,
            "ship_type_raw": str(body.get("Type")) if body.get("Type") is not None else None,
            "dim_a": a, "dim_b": b, "dim_c": c, "dim_d": d,
            "length": (a or 0) + (b or 0) or None,
            "width": (c or 0) + (d or 0) or None,
            "draught": body.get("MaximumStaticDraught"),
            "destination": (body.get("Destination") or "").strip() or None,
            "eta_raw": _eta_to_raw(body.get("Eta"), ts),
        }
    return None


@dataclass
class MicroBatchBuffer:
    """Tampon mémoire vidé périodiquement (micro-batchs)."""

    flush_interval_s: float
    positions: list[dict] = field(default_factory=list)
    statics: list[dict] = field(default_factory=list)
    last_flush: float = field(default_factory=time.monotonic)
    n_messages: int = 0

    def add(self, parsed: tuple[str, dict] | None) -> None:
        """Ajoute un message aplati au tampon."""
        if parsed is None:
            return
        self.n_messages += 1
        kind, row = parsed
        (self.positions if kind == "position" else self.statics).append(row)

    def due(self) -> bool:
        """Le délai de vidage est-il écoulé ?"""
        return time.monotonic() - self.last_flush >= self.flush_interval_s

    def drain(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Vide le tampon et renvoie (positions, statiques) en DataFrames."""
        pos = pd.DataFrame(self.positions, columns=POSITION_COLUMNS)
        sta = pd.DataFrame(self.statics, columns=STATIC_COLUMNS)
        self.positions, self.statics = [], []
        self.last_flush = time.monotonic()
        return pos, sta


FlushCallback = Callable[[pd.DataFrame, pd.DataFrame], None]


@dataclass
class CaptureStats:
    """Statistiques d'une session de capture."""

    messages: int = 0
    positions: int = 0
    statics: int = 0
    flushes: int = 0
    reconnects: int = 0
    errors: list[str] = field(default_factory=list)


def _flush(buffer: MicroBatchBuffer, on_flush: FlushCallback, stats: CaptureStats) -> None:
    pos, sta = buffer.drain()
    if pos.empty and sta.empty:
        return
    stats.positions += len(pos)
    stats.statics += len(sta)
    stats.flushes += 1
    on_flush(pos, sta)


async def capture_stream(url: str, subscription: dict, on_flush: FlushCallback,
                         duration_s: float, flush_interval_s: float = 60,
                         max_reconnects: int = 8, backoff_initial_s: float = 1,
                         backoff_max_s: float = 60,
                         on_message: Callable[[dict], None] | None = None) -> CaptureStats:
    """Capture le flux pendant ``duration_s`` secondes, avec reconnexion automatique.

    ``on_message`` (optionnel) reçoit chaque message aplati (affichage live).
    """
    import websockets

    stats = CaptureStats()
    buffer = MicroBatchBuffer(flush_interval_s)
    deadline = time.monotonic() + duration_s
    attempt = 0
    while time.monotonic() < deadline:
        try:
            async with websockets.connect(url, open_timeout=10, ping_interval=20,
                                          max_size=2 ** 22) as ws:
                # Abonnement envoyé immédiatement (< 3 s exigées par AISStream).
                await ws.send(json.dumps(subscription))
                attempt = 0
                while time.monotonic() < deadline:
                    remaining = max(0.1, min(5.0, deadline - time.monotonic()))
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
                    except asyncio.TimeoutError:
                        raw = None
                    if raw is not None:
                        stats.messages += 1
                        parsed = parse_message(raw)
                        buffer.add(parsed)
                        if parsed and on_message:
                            on_message(parsed[1])
                    if buffer.due():
                        _flush(buffer, on_flush, stats)
        except PermissionError:
            raise  # clé invalide : inutile de réessayer
        except Exception as exc:  # coupure réseau, fermeture serveur...
            stats.errors.append(f"{type(exc).__name__}: {exc}")
            if attempt >= max_reconnects:
                log.error("Abandon après %s reconnexions", attempt)
                break
            delay = backoff_delay(attempt, backoff_initial_s, backoff_max_s)
            attempt += 1
            stats.reconnects += 1
            log.warning("Connexion perdue (%s) → reconnexion dans %.0f s", exc, delay)
            await asyncio.sleep(min(delay, max(0.0, deadline - time.monotonic())))
    _flush(buffer, on_flush, stats)
    log.info("Capture terminée : %s messages, %s positions, %s statiques, %s vidages",
             stats.messages, stats.positions, stats.statics, stats.flushes)
    return stats


async def first_message(url: str, subscription: dict, timeout_s: float = 30) -> dict:
    """Test de connectivité : se connecte et attend au moins un message."""
    import websockets

    async def _run() -> dict:
        async with websockets.connect(url, open_timeout=10) as ws:
            await ws.send(json.dumps(subscription))
            raw = await ws.recv()
            parsed = parse_message(raw)
            return {"type": parsed[0] if parsed else "autre", "row": parsed[1] if parsed else None}

    return await asyncio.wait_for(_run(), timeout=timeout_s)


def iter_sample_messages(path: Path) -> Iterable[str]:
    """Rejoue un échantillon JSONL (éventuellement ``.gz``) de messages AISStream (fallback)."""
    import gzip
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield line


def replay_sample(path: Path, on_flush: FlushCallback, batch_size: int = 5000,
                  on_message: Callable[[dict], None] | None = None) -> CaptureStats:
    """Fallback hors ligne : même pipeline (aplatissement + micro-batchs) sur un fichier."""
    stats = CaptureStats()
    buffer = MicroBatchBuffer(flush_interval_s=float("inf"))
    for raw in iter_sample_messages(path):
        stats.messages += 1
        parsed = parse_message(raw)
        buffer.add(parsed)
        if parsed and on_message:
            on_message(parsed[1])
        if len(buffer.positions) + len(buffer.statics) >= batch_size:
            _flush(buffer, on_flush, stats)
    _flush(buffer, on_flush, stats)
    return stats

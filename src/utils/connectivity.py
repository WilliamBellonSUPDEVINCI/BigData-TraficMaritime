"""Étape 0 : tests de connectivité et état d'exécution (sources disponibles / fallback).

Règle : une source n'est « OK » que si elle renvoie un HTTP 200 (ou, pour
AISStream, au moins un message reçu en 30 s). Un 403, un 404 ou un timeout est
un échec et déclenche le mode fallback (échantillon local) pour cette source.

L'état est mémorisé dans ``data/cache/runtime.json`` pour les notebooks suivants.
Variable d'environnement ``AIS_FORCE_FALLBACK=1`` : force le fallback partout
(exécution hors ligne / démonstration / CI).
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import date

import pandas as pd
import requests

from src.config import ROOT, get_secret, zone
from src.extract.aisstream_client import build_subscription, first_message
from src.extract.batch_downloader import candidate_urls

RUNTIME_FILE = ROOT / "data" / "cache" / "runtime.json"


@dataclass
class SourceStatus:
    """Résultat d'un test de connectivité."""

    source: str
    ok: bool
    detail: str
    latency_s: float


def force_fallback() -> bool:
    """Fallback forcé par variable d'environnement."""
    return os.environ.get("AIS_FORCE_FALLBACK", "0").lower() in ("1", "true", "yes")


def _timed(source: str, fn) -> SourceStatus:
    t0 = time.perf_counter()
    try:
        ok, detail = fn()
    except Exception as exc:  # timeout, DNS, 403 transformé en exception...
        ok, detail = False, f"{type(exc).__name__}: {exc}"[:200]
    return SourceStatus(source, ok, detail, round(time.perf_counter() - t0, 2))


def check_aisstream(cfg: dict) -> SourceStatus:
    """Connexion WebSocket + abonnement + au moins un message en 30 s."""
    def run():
        key = get_secret("AISSTREAM_API_KEY")
        if not key:
            return False, "AISSTREAM_API_KEY absente (Secrets Colab ou .env)"
        a = cfg["aisstream"]
        sub = build_subscription(key, zone(cfg)["bounding_boxes"], a["message_types"])
        coro = first_message(a["url"], sub, a["connectivity_timeout_s"])
        try:
            asyncio.get_running_loop()
            import nest_asyncio  # boucle déjà active (Jupyter / Colab)
            nest_asyncio.apply()
        except RuntimeError:
            pass
        msg = asyncio.run(coro)
        return True, f"message {msg['type']} reçu (MMSI {(msg['row'] or {}).get('mmsi', '?')})"
    return _timed("AISStream (WebSocket)", run)


def check_batch(cfg: dict) -> SourceStatus:
    """HTTP 200 sur le premier fichier quotidien attendu (requête HEAD)."""
    src = zone(cfg)["batch_source"]
    def run():
        day = date.fromisoformat(cfg["batch"]["start_date"])
        for url in candidate_urls(cfg["batch"]["sources"][src], day):
            r = requests.head(url, timeout=20, allow_redirects=True)
            if r.status_code == 200:
                size = int(r.headers.get("Content-Length", 0)) / 1e6
                return True, f"HTTP 200 {url.rsplit('/', 1)[-1]} ({size:.0f} Mo)"
            last = r.status_code
        return False, f"HTTP {last} (fichier du {day} introuvable)"
    return _timed(f"Batch {src.upper()}", run)


def check_open_meteo(cfg: dict) -> SourceStatus:
    """HTTP 200 + données horaires sur l'API marine et l'API vent."""
    def run():
        (la0, lo0), (la1, lo1) = zone(cfg)["bounding_boxes"][0]
        lat, lon = (la0 + la1) / 2, (lo0 + lo1) / 2
        om = cfg["open_meteo"]
        d = cfg["batch"]["start_date"]
        r1 = requests.get(om["marine_url"], params={"latitude": lat, "longitude": lon,
                          "hourly": "wave_height", "start_date": d, "end_date": d}, timeout=30)
        r2 = requests.get(om["wind_url"], params={"latitude": lat, "longitude": lon,
                          "hourly": "wind_speed_10m", "start_date": d, "end_date": d}, timeout=30)
        ok = r1.status_code == 200 and r2.status_code == 200 and "hourly" in r1.json()
        return ok, f"marine HTTP {r1.status_code}, vent HTTP {r2.status_code}"
    return _timed("Open-Meteo", run)


def check_wpi(cfg: dict) -> SourceStatus:
    """HTTP 200 sur le World Port Index (repli : CSV versionné)."""
    def run():
        r = requests.get(cfg["ports"]["wpi_url"], timeout=30, stream=True)
        r.close()
        return r.status_code == 200, f"HTTP {r.status_code}"
    return _timed("World Port Index", run)


def run_connectivity(cfg: dict, warehouse_mode: str, warehouse_reason: str) -> tuple[pd.DataFrame, dict]:
    """Teste toutes les sources, mémorise l'état et renvoie (tableau, état)."""
    forced = force_fallback()
    checks = [] if forced else [check_aisstream(cfg), check_batch(cfg), check_open_meteo(cfg), check_wpi(cfg)]
    if forced:
        checks = [SourceStatus(s, False, "fallback forcé (AIS_FORCE_FALLBACK=1)", 0.0)
                  for s in ("AISStream (WebSocket)", f"Batch {zone(cfg)['batch_source'].upper()}",
                            "Open-Meteo", "World Port Index")]
    checks.append(SourceStatus("BigQuery", warehouse_mode != "local",
                               f"mode {warehouse_mode} — {warehouse_reason}", 0.0))
    state = {
        "aisstream": checks[0].ok, "batch": checks[1].ok, "open_meteo": checks[2].ok,
        "wpi": checks[3].ok, "warehouse_mode": warehouse_mode, "forced_fallback": forced,
    }
    RUNTIME_FILE.parent.mkdir(parents=True, exist_ok=True)
    RUNTIME_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    table = pd.DataFrame([asdict(c) for c in checks])
    table["statut"] = table["ok"].map({True: "✅ OK", False: "❌ ÉCHEC → fallback"})
    return table[["source", "statut", "detail", "latency_s"]], state


def load_runtime() -> dict:
    """État mémorisé par le notebook 00 (sinon : tout en fallback sauf détection BigQuery)."""
    if RUNTIME_FILE.exists():
        state = json.loads(RUNTIME_FILE.read_text(encoding="utf-8"))
    else:
        state = {"aisstream": False, "batch": False, "open_meteo": False, "wpi": False,
                 "warehouse_mode": None, "forced_fallback": force_fallback()}
    if force_fallback():
        state.update(aisstream=False, batch=False, open_meteo=False, wpi=False, forced_fallback=True)
    return state

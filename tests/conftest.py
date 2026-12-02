"""Fixtures communes : configuration et constructeur de positions synthétiques."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_config()


@pytest.fixture
def make_track():
    """Fabrique une trajectoire : liste de (minutes, lat, lon, sog) → DataFrame de positions."""
    def _make(points, mmsi=219000001, t0="2025-02-20 00:00", category="cargo", source="dma"):
        rows = []
        for minutes, lat, lon, sog in points:
            ts = pd.Timestamp(t0, tz="UTC") + pd.Timedelta(minutes=minutes)
            rows.append({"ts": ts, "position_date": ts.date(), "mmsi": mmsi, "lat": lat, "lon": lon,
                         "sog": sog, "cog": 90.0, "heading": 90.0, "nav_status_code": 0,
                         "ship_category": category, "length": 150.0, "draught": 7.0,
                         "_source": source, "_ingested_at": pd.Timestamp("2025-03-01", tz="UTC"),
                         "_ingest_date": pd.Timestamp("2025-03-01").date(), "_run_id": "test"})
        return pd.DataFrame(rows)
    return _make


@pytest.fixture
def ports() -> pd.DataFrame:
    return pd.DataFrame([
        {"port_id": "AAA", "port_name": "Port A", "country": "DK", "lat": 55.0, "lon": 12.0,
         "harbor_size": "L", "radius_km": 3.0, "source": "test"},
        {"port_id": "BBB", "port_name": "Port B", "country": "SE", "lat": 56.0, "lon": 12.0,
         "harbor_size": "M", "radius_km": 2.0, "source": "test"},
    ])

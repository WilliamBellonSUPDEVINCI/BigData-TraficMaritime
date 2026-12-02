"""Aplatissement des messages AISStream, normalisation DMA et syntaxe des scripts SQL."""
import json
from pathlib import Path

import pandas as pd
import pytest

from src.config import ROOT
from src.extract.aisstream_client import build_subscription, parse_message, parse_time_utc
from src.extract.batch_downloader import normalize_chunk, resample_per_minute
from src.pipeline import sql_params, used_params
from src.utils.bq_client import Warehouse
from src.utils.retry import backoff_delay

POS_MSG = {
    "MessageType": "PositionReport",
    "MetaData": {"MMSI": 219000001, "ShipName": "ALPHA ", "latitude": 55.5, "longitude": 12.1,
                 "time_utc": "2025-02-20 10:15:30.123456789 +0000 UTC"},
    "Message": {"PositionReport": {"UserID": 219000001, "Latitude": 55.5, "Longitude": 12.1, "Sog": 11.2,
                                   "Cog": 45.0, "TrueHeading": 44, "NavigationalStatus": 0, "RateOfTurn": 0}},
}
STATIC_MSG = {
    "MessageType": "ShipStaticData",
    "MetaData": {"MMSI": 219000001, "time_utc": "2025-12-30 10:00:00.0 +0000 UTC"},
    "Message": {"ShipStaticData": {"UserID": 219000001, "Name": "ALPHA", "Type": 70, "ImoNumber": 9000001,
                                   "Dimension": {"A": 100, "B": 50, "C": 10, "D": 12},
                                   "MaximumStaticDraught": 7.5, "Destination": "AARHUS",
                                   "Eta": {"Month": 1, "Day": 2, "Hour": 8, "Minute": 30}}},
}


def test_subscription_format():
    sub = build_subscription("KEY", [[[54, 9.5], [58, 19]]], ["PositionReport"])
    assert set(sub) == {"APIKey", "BoundingBoxes", "FilterMessageTypes"}
    assert sub["BoundingBoxes"][0][0] == [54, 9.5]


def test_parse_position_message():
    kind, row = parse_message(json.dumps(POS_MSG))
    assert kind == "position"
    assert row["mmsi"] == 219000001 and row["sog"] == 11.2 and row["nav_status_raw"] == "0"
    assert row["ts"] == pd.Timestamp("2025-02-20 10:15:30.123456", tz="UTC")
    assert row["ship_name"] == "ALPHA"


def test_parse_static_message_eta_year_rollover():
    kind, row = parse_message(json.dumps(STATIC_MSG).encode())
    assert kind == "static"
    assert row["length"] == 150 and row["width"] == 22 and row["ship_type_raw"] == "70"
    assert row["eta_raw"] == "02/01/2026 08:30:00"   # janvier après un message de décembre → année suivante


def test_parse_errors():
    assert parse_message("pas du json") is None
    assert parse_message(json.dumps({"MessageType": "UnknownMessage", "MetaData": {"MMSI": 1}})) is None
    with pytest.raises(PermissionError):
        parse_message(json.dumps({"error": "Api Key Is Not Valid"}))
    assert parse_time_utc("n'importe quoi") is None


def test_backoff():
    assert [backoff_delay(i, 1, 60) for i in range(8)] == [1, 2, 4, 8, 16, 32, 60, 60]


def test_normalize_dma_and_resample():
    chunk = pd.DataFrame({
        "# Timestamp": ["20/02/2025 00:00:00", "20/02/2025 00:00:30", "20/02/2025 00:01:05"],
        "Type of mobile": ["Class A"] * 3, "MMSI": ["219000001"] * 3,
        "Latitude": ["55.1", "55.2", "55.3"], "Longitude": ["12.0"] * 3,
        "Navigational status": ["Under way using engine"] * 3, "ROT": [None] * 3, "SOG": ["10", "10", "10"],
        "COG": ["0"] * 3, "Heading": ["0"] * 3, "IMO": ["Unknown"] * 3, "Callsign": ["X"] * 3,
        "Name": ["A"] * 3, "Ship type": ["Cargo"] * 3, "Cargo type": [None] * 3, "Width": ["20"] * 3,
        "Length": ["150"] * 3, "Type of position fixing device": ["GPS"] * 3, "Draught": ["7"] * 3,
        "Destination": ["AARHUS"] * 3, "ETA": ["21/02/2025 10:00:00"] * 3, "Data source type": ["AIS"] * 3,
        "A": [None] * 3, "B": [None] * 3, "C": [None] * 3, "D": [None] * 3,
    })
    df = normalize_chunk(chunk, "dma")
    assert df["ts"].dt.tz is not None and df["lat"].dtype == float
    assert len(resample_per_minute(df, 60)) == 2


SQL_FILES = sorted((ROOT / "sql").glob("*.sql"))


@pytest.mark.parametrize("mode", ["sandbox", "billing"])
@pytest.mark.parametrize("path", SQL_FILES, ids=lambda p: p.name)
def test_sql_renders_and_parses_as_bigquery(cfg, mode, path: Path):
    sqlglot = pytest.importorskip("sqlglot")
    wh = Warehouse(cfg=cfg, mode=mode, project="proj", datasets=dict(cfg["bigquery"]["datasets"]))
    sql = wh.render_sql(path.read_text(encoding="utf-8"))
    assert "${" not in sql
    assert [s for s in sqlglot.parse(sql, read="bigquery") if s]
    # tous les paramètres @nom utilisés sont fournis par la configuration
    params = sql_params(cfg, pd.Timestamp("2025-02-01").date(), pd.Timestamp("2025-02-02").date(), "r")
    import re
    code = re.sub(r"--[^\n]*", "", sql)            # ignore les commentaires
    used = set(re.findall(r"@([a-z_]+)", code))
    assert used <= set(used_params(sql, params)), used - set(params)
    if mode == "billing" and "positions_partition" in path.read_text(encoding="utf-8"):
        assert "require_partition_filter" in sql

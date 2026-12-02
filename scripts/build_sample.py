"""Construit l'échantillon hors ligne ``data/sample/`` à partir d'un vrai fichier DMA.

Usage ::

    python scripts/build_sample.py --zip chemin/aisdk-2025-02-20.zip --live-hours 1

Produit :

* ``dma_positions_sample.parquet`` : positions historiques (schéma ``ais_raw.positions_hist``),
  zone et types de navires de la configuration, 1 position / minute / navire ;
* ``aisstream_sample.jsonl.gz`` : la ou les dernières heures du même fichier, **non
  sous-échantillonnées**, converties au format JSON des messages AISStream
  (``PositionReport`` + un ``ShipStaticData`` par navire). Ce n'est pas une
  capture réelle AISStream : cela permet de rejouer le speed layer hors ligne ;
* ``weather_sample.parquet`` : météo Open-Meteo réelle de la journée sur la grille ;
* ``sample_stats.json`` : volumétrie avant / après filtrage.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, zone  # noqa: E402
from src.extract.batch_downloader import (  # noqa: E402
    in_bboxes, iter_csv_chunks, normalize_chunk, resample_per_minute, vessel_categories)
from src.extract.open_meteo import fetch_weather  # noqa: E402
from src.transform.ais_codes import decode_nav_status  # noqa: E402

DMA_TYPE_TO_CODE = {"cargo": 70, "tanker": 80, "passenger": 60, "fishing": 30,
                    "pleasure": 37, "sailing": 36, "tug": 52, "hsc": 40}


def to_position_message(r: pd.Series) -> dict:
    """Ligne DMA → message AISStream ``PositionReport``."""
    t = r["ts"].strftime("%Y-%m-%d %H:%M:%S.000000000 +0000 UTC")
    def num(v, default):  # noqa: E306
        return default if pd.isna(v) else float(v)
    return {
        "MessageType": "PositionReport",
        "MetaData": {"MMSI": int(r["mmsi"]), "ShipName": r["name"] if isinstance(r["name"], str) else "",
                     "latitude": float(r["lat"]), "longitude": float(r["lon"]), "time_utc": t},
        "Message": {"PositionReport": {
            "UserID": int(r["mmsi"]), "Latitude": float(r["lat"]), "Longitude": float(r["lon"]),
            "Sog": num(r["sog"], 102.3), "Cog": num(r["cog"], 360.0),
            "TrueHeading": int(num(r["heading"], 511)), "RateOfTurn": num(r["rot"], -128),
            "NavigationalStatus": decode_nav_status(r["nav_status_raw"]), "Valid": True}},
    }


def to_static_message(r: pd.Series) -> dict:
    """Dernier état statique DMA d'un navire → message AISStream ``ShipStaticData``."""
    t = r["ts"].strftime("%Y-%m-%d %H:%M:%S.000000000 +0000 UTC")
    length = 0 if pd.isna(r["length"]) else int(r["length"])
    width = 0 if pd.isna(r["width"]) else int(r["width"])
    eta = pd.to_datetime(r["eta_raw"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    eta_d = {"Month": 0, "Day": 0, "Hour": 24, "Minute": 60} if pd.isna(eta) else \
        {"Month": eta.month, "Day": eta.day, "Hour": eta.hour, "Minute": eta.minute}
    stype = str(r["ship_type_raw"]).strip().lower()
    return {
        "MessageType": "ShipStaticData",
        "MetaData": {"MMSI": int(r["mmsi"]), "ShipName": r["name"] if isinstance(r["name"], str) else "",
                     "latitude": float(r["lat"]), "longitude": float(r["lon"]), "time_utc": t},
        "Message": {"ShipStaticData": {
            "UserID": int(r["mmsi"]), "Name": r["name"] if isinstance(r["name"], str) else "",
            "CallSign": r["callsign"] if isinstance(r["callsign"], str) else "",
            "ImoNumber": int(r["imo"]) if str(r["imo"]).isdigit() else 0,
            "Type": DMA_TYPE_TO_CODE.get(stype, 0),
            "Dimension": {"A": length // 2, "B": length - length // 2, "C": width // 2, "D": width - width // 2},
            "MaximumStaticDraught": 0.0 if pd.isna(r["draught"]) else float(r["draught"]),
            "Destination": r["destination"] if isinstance(r["destination"], str) else "",
            "Eta": eta_d, "Valid": True}},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--live-hours", type=float, default=1.0)
    ap.add_argument("--live-min-interval-s", type=int, default=20)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "sample")
    ap.add_argument("--no-weather", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    z = zone(cfg)
    bboxes, cats = z["bounding_boxes"], cfg["batch"]["ship_categories"]
    args.out.mkdir(parents=True, exist_ok=True)

    rows_read = rows_zone = 0
    hist_parts, live_parts = [], []
    live_start = None
    for i, chunk in enumerate(iter_csv_chunks(args.zip, cfg["batch"]["chunksize"])):
        rows_read += len(chunk)
        df = normalize_chunk(chunk, "dma")
        df = df[df["mobile_type"].isin(["Class A", "Class B"]) & in_bboxes(df["lat"], df["lon"], bboxes)]
        rows_zone += len(df)
        if live_start is None and len(df):
            day = df["ts"].min().normalize()
            live_start = day + pd.Timedelta(hours=24 - args.live_hours)
        live_parts.append(df[df["ts"] >= live_start])
        hist_parts.append(resample_per_minute(df[df["ts"] < live_start], cfg["batch"]["resample_seconds"]))
        print(f"morceau {i + 1}: {rows_read:,} lignes lues, {rows_zone:,} dans la zone", flush=True)

    hist = resample_per_minute(pd.concat(hist_parts, ignore_index=True), cfg["batch"]["resample_seconds"])
    live = pd.concat(live_parts, ignore_index=True)
    # Catégorie par navire sur la journée entière (historique + live)
    categories = vessel_categories(pd.concat([hist, live], ignore_index=True))
    keep = set(categories[categories.isin(cats)].index)
    hist = hist[hist["mmsi"].isin(keep)].reset_index(drop=True)
    live = live[live["mmsi"].isin(keep)].sort_values("ts").reset_index(drop=True)
    # Allègement : au plus 1 message par navire et par fenêtre de N s (reste plus dense
    # que 1 / min, ce qui permet de démontrer le sous-échantillonnage du nettoyage).
    bucket = live["ts"].dt.floor(f"{args.live_min_interval_s}s")
    live = live[~live.assign(_b=bucket).duplicated(["mmsi", "_b"])].reset_index(drop=True)

    hist.to_parquet(args.out / "dma_positions_sample.parquet", index=False, compression="zstd")
    with gzip.open(args.out / "aisstream_sample.jsonl.gz", "wt", encoding="utf-8") as fh:
        statics = hist.sort_values("ts").groupby("mmsi").tail(1)
        statics = statics[statics["mmsi"].isin(live["mmsi"].unique())]
        for _, r in statics.iterrows():
            r = r.copy()
            r["ts"] = live_start
            fh.write(json.dumps(to_static_message(r)) + "\n")
        for _, r in live.iterrows():
            fh.write(json.dumps(to_position_message(r)) + "\n")

    if not args.no_weather:
        d = hist["ts"].min().date().isoformat()
        w = fetch_weather(cfg, bboxes, d, d)
        w.to_parquet(args.out / "weather_sample.parquet", index=False)

    stats = {
        "source_file": args.zip.name, "rows_read": rows_read, "rows_in_zone_class_ab": rows_zone,
        "hist_rows_resampled_filtered": len(hist), "hist_vessels": int(hist["mmsi"].nunique()),
        f"live_messages_positions_kept_1_per_{args.live_min_interval_s}s": len(live),
        "live_messages_static": len(statics), "live_vessels": int(live["mmsi"].nunique()),
        "categories": categories[categories.isin(cats)].value_counts().to_dict(),
        "live_start_utc": str(live_start),
    }
    (args.out / "sample_stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    np.random.seed(0)
    main()

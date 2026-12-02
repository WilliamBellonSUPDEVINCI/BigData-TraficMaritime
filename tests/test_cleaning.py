"""Filtrage des valeurs invalides, doublons, sous-échantillonnage et sauts aberrants."""
import numpy as np
import pandas as pd

from src.transform.cleaning import (flag_rejections, harmonize_declarations, null_unavailable,
                                    parse_eta, valid_mmsi)


def test_valid_mmsi(cfg):
    s = pd.Series([219000001, 12345678, 1234567890, 111111111, 999999999, 2190064, 970012345, 265123456])
    assert valid_mmsi(s, cfg["cleaning"]["test_mmsi"]).tolist() == \
        [True, False, False, False, False, False, False, True]


def test_unavailable_values_become_null(cfg, make_track):
    df = make_track([(0, 55.0, 12.0, 102.3), (1, 55.0, 12.0, 5.0)])
    df.loc[0, ["cog", "heading"]] = [360.0, 511.0]
    df.loc[1, "sog"] = 75.0  # > max_sog_kn
    out = null_unavailable(df, cfg["cleaning"])
    assert out["sog"].isna().all()
    assert np.isnan(out.loc[0, "cog"]) and np.isnan(out.loc[0, "heading"])
    assert out.loc[1, "cog"] == 90.0


def test_invalid_position_and_mmsi_rejected(cfg, make_track):
    df = pd.concat([
        make_track([(0, 91.0, 12.0, 5.0)]),                 # latitude « non disponible »
        make_track([(0, 55.0, 181.0, 5.0)], mmsi=219000002),  # longitude « non disponible »
        make_track([(0, 55.0, 12.0, 5.0)], mmsi=123456789),   # MMSI de test
        make_track([(0, 55.0, 12.0, 5.0)], mmsi=219000003),   # valide
    ], ignore_index=True)
    out = flag_rejections(df, cfg["cleaning"])
    reasons = out.set_index("mmsi")["reject_reason"].to_dict()
    assert reasons[219000001] == "invalid_position"
    assert reasons[219000002] == "invalid_position"
    assert reasons[123456789] == "invalid_mmsi"
    assert pd.isna(reasons[219000003])


def test_duplicates_and_resampling(cfg, make_track):
    df = make_track([(0, 55.0, 12.0, 10.0), (0, 55.0, 12.0, 10.0), (0.5, 55.001, 12.0, 10.0),
                     (1.0, 55.003, 12.0, 10.0)])
    out = flag_rejections(df, cfg["cleaning"], resample_s=60)
    assert out["reject_reason"].tolist() == [None, "duplicate", "resampled", None] or \
        out["reject_reason"].fillna("kept").tolist() == ["kept", "duplicate", "resampled", "kept"]


def test_isolated_speed_jump_rejected_but_neighbours_kept(cfg, make_track):
    # Trajet régulier à ~12 nd vers l'est, avec un point aberrant à 1° de latitude.
    pts = [(m, 55.0, 12.0 + 0.0063 * m, 12.0) for m in range(6)]
    pts[3] = (3, 56.0, 12.0 + 0.0063 * 3, 12.0)
    out = flag_rejections(make_track(pts), cfg["cleaning"])
    assert out["reject_reason"].fillna("kept").tolist() == ["kept", "kept", "kept", "speed_jump", "kept", "kept"]


def test_parse_eta_and_declarations():
    eta = parse_eta(pd.Series(["21/02/2025 14:30:00", "Unknown", None]))
    assert eta.iloc[0] == pd.Timestamp("2025-02-21 14:30", tz="UTC")
    assert eta.iloc[1:].isna().all()
    raw = pd.DataFrame({
        "ts": pd.to_datetime(["2025-02-20 00:00", "2025-02-20 00:01", "2025-02-20 00:02"], utc=True),
        "mmsi": [219000001] * 3, "name": ["ALPHA", "ALPHA", "ALPHA"], "imo": ["Unknown"] * 3,
        "callsign": ["OXAB"] * 3, "ship_type_raw": ["Cargo"] * 3, "length": [150.0] * 3,
        "width": [20.0] * 3, "draught": [7.0, 7.0, 7.5], "destination": ["AARHUS"] * 3,
        "eta_raw": ["21/02/2025 14:30:00"] * 3, "_source": ["dma"] * 3,
    })
    decl = harmonize_declarations(raw, None)
    assert len(decl) == 2                         # seul le changement de tirant d'eau crée un état
    assert decl["ship_category"].eq("cargo").all()
    assert decl["imo"].isna().all()               # « Unknown » → NULL

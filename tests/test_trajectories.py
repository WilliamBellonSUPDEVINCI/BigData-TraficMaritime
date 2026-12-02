"""Segmentation des trajectoires et silences AIS."""
import pandas as pd
import pytest

from src.transform.enrichment import assign_segments
from src.transform.trajectories import build_trajectories, detect_dark_periods


def test_new_segment_after_gap(make_track):
    # 0-10 min, puis silence de 45 min (> 30), puis 55-60 min
    df = make_track([(0, 55.0, 12.0, 10), (5, 55.01, 12.0, 10), (10, 55.02, 12.0, 10),
                     (55, 55.10, 12.0, 10), (60, 55.11, 12.0, 10)])
    seg = assign_segments(df, gap_min=30)
    assert seg["segment_id"].tolist() == ["219000001-1"] * 3 + ["219000001-2"] * 2
    assert seg.loc[0, "step_km"] == 0 and seg.loc[3, "step_km"] == 0  # pas de distance à travers le trou
    assert seg.loc[1, "step_km"] == pytest.approx(1.112, abs=0.01)


def test_segments_are_per_vessel(make_track):
    a = make_track([(0, 55.0, 12.0, 10), (1, 55.01, 12.0, 10)], mmsi=219000001)
    b = make_track([(0, 56.0, 12.0, 10), (1, 56.01, 12.0, 10)], mmsi=219000002)
    seg = assign_segments(pd.concat([a, b], ignore_index=True), gap_min=30)
    assert seg.groupby("mmsi")["segment_id"].nunique().tolist() == [1, 1]


def test_trajectory_distance_and_speed(make_track, ports):
    # 60 min à vitesse constante : 0,2° de latitude ≈ 22,24 km ≈ 12 nd
    df = make_track([(m, 55.0 + 0.2 * m / 60, 12.0, 12.0) for m in range(0, 61, 5)])
    df = assign_segments(df, 30)
    df["port_id"], df["in_port"] = "AAA", [True] + [False] * (len(df) - 1)
    t = build_trajectories(df)
    assert len(t) == 1
    assert t.loc[0, "distance_km"] == pytest.approx(22.24, abs=0.05)
    assert t.loc[0, "avg_speed_kn"] == pytest.approx(12.0, abs=0.1)
    assert t.loc[0, "start_port"] == "AAA" and pd.isna(t.loc[0, "end_port"])


def test_dark_period_only_at_sea(make_track):
    df = make_track([(0, 55.5, 12.0, 10), (200, 55.6, 12.0, 10), (210, 55.61, 12.0, 10), (400, 55.0, 12.0, 0)])
    df["in_port"] = [False, False, False, True]
    dark = detect_dark_periods(df, min_gap_h=2)
    assert len(dark) == 1                           # le 2e silence se termine au port
    assert dark.loc[0, "gap_h"] == pytest.approx(200 / 60, abs=1e-3)

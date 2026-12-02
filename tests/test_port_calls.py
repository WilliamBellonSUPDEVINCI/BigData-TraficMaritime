"""Détection des arrêts, escales, mouillages et temps d'attente."""
import pandas as pd
import pytest

from src.transform.port_calls import build_port_calls, detect_stops


def _voyage(make_track):
    """Navire qui arrive, mouille 3 h à ~10 km du port A, entre au port, reste 5 h, repart."""
    pts = []
    pts += [(m, 54.7 + 0.002 * m, 12.0, 10.0) for m in range(0, 60, 5)]           # approche
    pts += [(m, 54.91, 12.0, 0.1) for m in range(60, 240, 5)]                        # mouillage (10 km)
    pts += [(m, 54.91 + 0.0018 * (m - 240), 12.0, 6.0) for m in range(240, 290, 5)]  # entrée au port
    pts += [(m, 55.0, 12.0, 0.0) for m in range(290, 590, 5)]                        # à quai (5 h)
    pts += [(m, 55.0 + 0.003 * (m - 590), 12.0, 10.0) for m in range(590, 650, 5)]   # départ
    df = make_track(pts)
    df["in_port"] = False
    return df


def test_stops_classified(cfg, make_track, ports):
    stops = detect_stops(_voyage(make_track), ports, cfg)
    assert stops["kind"].tolist() == ["mouillage", "escale"]
    assert stops["port_id"].tolist() == ["AAA", "AAA"]
    assert stops.loc[1, "duration_min"] == pytest.approx(295, abs=1)
    assert stops["start_observed"].all() and stops["end_observed"].all()


def test_short_stop_ignored(cfg, make_track, ports):
    df = make_track([(m, 55.5, 12.0, 0.2) for m in range(0, 15, 1)] +
                    [(m, 55.5 + 0.001 * m, 12.0, 8.0) for m in range(15, 30)])
    assert detect_stops(df, ports, cfg).empty      # 14 min < 20 min


def test_port_call_with_waiting_time(cfg, make_track, ports):
    df = _voyage(make_track)
    stops = detect_stops(df, ports, cfg)
    decl = pd.DataFrame({"ts": [pd.Timestamp("2025-02-20 00:00", tz="UTC")], "mmsi": [219000001],
                         "eta_declared": [pd.Timestamp("2025-02-20 03:00", tz="UTC")]})
    esc = build_port_calls(stops, ports, decl, cfg)
    assert len(esc) == 1
    e = esc.iloc[0]
    assert e["port_id"] == "AAA" and e["port_name"] == "Port A"
    assert e["arrival_ts"] == pd.Timestamp("2025-02-20 04:50", tz="UTC")
    assert e["wait_h"] == pytest.approx((290 - 60) / 60, abs=0.01)  # début mouillage → arrivée à quai
    assert e["eta_gap_h"] == pytest.approx(4.0 + 50 / 60 - 3.0, abs=0.01)
    assert bool(e["arrival_observed"]) and bool(e["departure_observed"])


def test_consecutive_berth_stops_merged(cfg, make_track, ports):
    # deux arrêts à quai séparés par un court déplacement (changement de poste) → une escale
    pts = [(m, 55.0, 12.0, 0.0) for m in range(0, 60, 5)] + \
          [(m, 55.002, 12.0, 2.0) for m in range(60, 80, 5)] + \
          [(m, 55.004, 12.0, 0.0) for m in range(80, 140, 5)]
    stops = detect_stops(make_track(pts), ports, cfg)
    assert len(stops) == 2
    esc = build_port_calls(stops, ports, pd.DataFrame(columns=["ts", "mmsi", "eta_declared"]), cfg)
    assert len(esc) == 1 and esc.loc[0, "n_stops"] == 2
    assert not bool(esc.loc[0, "arrival_observed"])   # premier point du navire : arrivée non observée

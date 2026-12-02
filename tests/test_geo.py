"""Calculs de distance et de cap (équivalents de ST_DISTANCE)."""
import numpy as np
import pandas as pd
import pytest

from src.utils.geo import angle_diff_deg, bearing_deg, grid_cell, haversine_km, in_bboxes, nearest_point


def test_haversine_known_distances():
    # 1° de latitude ≈ 111,19 km sur la sphère de rayon moyen
    assert haversine_km(55, 12, 56, 12) == pytest.approx(111.195, abs=0.01)
    # Copenhague → Aarhus ≈ 156 km
    assert haversine_km(55.6761, 12.5683, 56.1629, 10.2039) == pytest.approx(156.0, abs=2.0)
    assert haversine_km(55, 12, 55, 12) == 0


def test_haversine_vectorized():
    d = haversine_km(np.array([55, 55]), np.array([12, 12]), np.array([55, 56]), np.array([13, 12]))
    assert d.shape == (2,)
    assert d[0] == pytest.approx(63.8, abs=0.2)   # 1° de longitude à 55° N


def test_bearing_and_angle_diff():
    assert bearing_deg(55, 12, 56, 12) == pytest.approx(0.0, abs=1e-6)
    assert bearing_deg(55, 12, 55, 13) == pytest.approx(89.6, abs=0.2)
    assert bearing_deg(56, 12, 55, 12) == pytest.approx(180.0, abs=1e-6)
    assert angle_diff_deg(350, 10) == pytest.approx(20)
    assert angle_diff_deg(10, 350) == pytest.approx(20)
    assert angle_diff_deg(0, 180) == pytest.approx(180)


def test_grid_cell_matches_sql_rule():
    # SQL : ROUND(FLOOR(x / r) * r + r / 2, 6)
    assert grid_cell([55.74, 55.76, -0.01], 0.5).tolist() == [55.75, 55.75, -0.25]


def test_nearest_point_and_bbox(ports):
    idx, dist = nearest_point([55.01, 55.9], [12.0, 12.0], ports["lat"], ports["lon"])
    assert idx.tolist() == [0, 1]
    assert dist[0] == pytest.approx(1.112, abs=0.01)
    m = in_bboxes(pd.Series([55.0, 60.0]), pd.Series([12.0, 12.0]), [[[54, 9.5], [58, 19]]])
    assert m.tolist() == [True, False]

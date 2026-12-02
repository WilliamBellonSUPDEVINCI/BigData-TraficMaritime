"""Décodage des codes AIS (type de navire, statut de navigation)."""
import pandas as pd
import pytest

from src.transform.ais_codes import (build_reference_codes, decode_nav_status, decode_ship_type,
                                     nav_status_label, ship_type_category, ship_type_label)


@pytest.mark.parametrize("code,expected", [
    (70, "cargo"), (79, "cargo"), (80, "tanker"), (89, "tanker"), (60, "passenger"), (69, "passenger"),
    (30, "fishing"), (36, "pleasure"), (37, "pleasure"), (52, "tug"), (31, "tug"), (40, "high_speed"),
    (50, "service"), (35, "military"), (25, "wig"), (90, "other"), (0, "unknown"), (None, "unknown"),
])
def test_ship_type_category_numeric(code, expected):
    assert ship_type_category(code) == expected


@pytest.mark.parametrize("raw,expected", [
    ("Cargo", "cargo"), ("Tanker", "tanker"), ("Passenger", "passenger"), (" Fishing ", "fishing"),
    ("Undefined", "unknown"), ("Pleasure", "pleasure"), ("Sailing", "pleasure"), ("HSC", "high_speed"),
    ("71", "cargo"), ("84.0", "tanker"), ("Libellé exotique", "other"), (float("nan"), "unknown"),
])
def test_decode_ship_type_text_and_codes(raw, expected):
    assert decode_ship_type(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    ("Under way using engine", 0), ("At anchor", 1), ("Moored", 5), ("Engaged in fishing", 7),
    ("Restricted maneuverability", 3), ("Unknown value", 15), ("5", 5), ("1.0", 1),
    ("42", 15), (None, 15), ("n'importe quoi", 15),
])
def test_decode_nav_status(raw, expected):
    assert decode_nav_status(raw) == expected


def test_labels_are_french():
    assert nav_status_label(1) == "Au mouillage"
    assert nav_status_label(None) == "Non défini"
    assert ship_type_label(70) == "Cargo"
    assert ship_type_label(71) == "Cargo (cat. X)"


def test_reference_table_is_unique_and_complete():
    ref = build_reference_codes()
    assert not ref.duplicated(["domain", "raw_value"]).any()
    assert (ref["raw_value"] == ref["raw_value"].str.lower()).all()
    ship = ref[ref["domain"] == "ship_type"]
    assert set(map(str, range(100))) <= set(ship["raw_value"])
    nav = ref[ref["domain"] == "nav_status"]
    assert set(nav["code"].dropna().astype(int)) == set(range(16))
    assert pd.api.types.is_integer_dtype(ref["code"])

"""Décodage des codes AIS (type de navire, statut de navigation).

Source unique de vérité : les mêmes dictionnaires alimentent le traitement
pandas (mode local) et la table de référence ``ais_clean.ref_codes`` utilisée
par les scripts SQL BigQuery. Référence : recommandation UIT-R M.1371.

Les sources n'encodent pas ces champs de la même manière :

* AISStream et NOAA : codes numériques (ex. ``70`` = cargo) ;
* DMA : libellés texte en anglais (ex. ``"Cargo"``, ``"Under way using engine"``).
"""
from __future__ import annotations

import pandas as pd

# --------------------------------------------------------------------------- #
# Statut de navigation (message AIS 1/2/3, champ « Navigational status »)
# --------------------------------------------------------------------------- #
NAV_STATUS: dict[int, tuple[str, str]] = {
    0: ("under way using engine", "En route au moteur"),
    1: ("at anchor", "Au mouillage"),
    2: ("not under command", "Non maître de sa manœuvre"),
    3: ("restricted manoeuverability", "Capacité de manœuvre restreinte"),
    4: ("constrained by her draught", "Handicapé par son tirant d'eau"),
    5: ("moored", "Amarré"),
    6: ("aground", "Échoué"),
    7: ("engaged in fishing", "En pêche"),
    8: ("under way sailing", "En route à la voile"),
    9: ("reserved for future amendment [hsc]", "Réservé (HSC)"),
    10: ("reserved for future amendment [wig]", "Réservé (WIG)"),
    11: ("power-driven vessel towing astern", "Remorquage par l'arrière"),
    12: ("power-driven vessel pushing ahead or towing alongside", "Poussage / remorquage à couple"),
    13: ("reserved for future use", "Réservé"),
    14: ("ais-sart", "AIS-SART / MOB / EPIRB actif"),
    15: ("unknown value", "Non défini"),
}

# Variantes orthographiques rencontrées dans les fichiers DMA.
NAV_STATUS_ALIASES: dict[str, int] = {
    "restricted maneuverability": 3,
    "restricted manoeuvrability": 3,
    "undefined": 15,
    "unknown": 15,
    "not defined": 15,
}

# --------------------------------------------------------------------------- #
# Type de navire (message AIS 5, champ « Ship type », codes 0-99)
# --------------------------------------------------------------------------- #
SHIP_CATEGORY_FR: dict[str, str] = {
    "cargo": "Cargo",
    "tanker": "Pétrolier / chimiquier",
    "passenger": "Passagers (ferry, croisière)",
    "high_speed": "Engin à grande vitesse",
    "fishing": "Pêche",
    "pleasure": "Plaisance / voile",
    "tug": "Remorqueur",
    "service": "Service (pilote, SAR, dragage...)",
    "military": "Militaire",
    "wig": "Effet de sol (WIG)",
    "other": "Autre",
    "unknown": "Inconnu",
}

_SPECIAL_CODES: dict[int, tuple[str, str]] = {
    30: ("fishing", "Pêche"),
    31: ("tug", "Remorquage"),
    32: ("tug", "Remorquage (> 200 m ou > 25 m de large)"),
    33: ("service", "Dragage / travaux sous-marins"),
    34: ("service", "Opérations de plongée"),
    35: ("military", "Opérations militaires"),
    36: ("pleasure", "Voilier"),
    37: ("pleasure", "Plaisance"),
    50: ("service", "Pilote"),
    51: ("service", "Recherche et sauvetage"),
    52: ("tug", "Remorqueur"),
    53: ("service", "Navire de servitude portuaire"),
    54: ("service", "Lutte antipollution"),
    55: ("service", "Forces de l'ordre"),
    58: ("service", "Transport médical"),
    59: ("service", "Navire non belligérant"),
}

# Libellés texte de la DMA → catégorie.
DMA_SHIP_TYPE_TEXT: dict[str, str] = {
    "cargo": "cargo", "tanker": "tanker", "passenger": "passenger",
    "hsc": "high_speed", "fishing": "fishing", "pleasure": "pleasure",
    "sailing": "pleasure", "tug": "tug", "towing": "tug",
    "towing long/wide": "tug", "pilot": "service", "sar": "service",
    "dredging": "service", "diving": "service", "port tender": "service",
    "anti-pollution": "service", "law enforcement": "service",
    "medical": "service", "not party to conflict": "service",
    "military": "military", "wig": "wig", "other": "other",
    "spare 1": "other", "spare 2": "other", "reserved": "other",
    "undefined": "unknown", "unknown": "unknown", "": "unknown",
}


def ship_type_category(code: int | float | None) -> str:
    """Catégorie (cargo, tanker, ...) d'un code numérique de type de navire."""
    if code is None or pd.isna(code):
        return "unknown"
    c = int(code)
    if c in _SPECIAL_CODES:
        return _SPECIAL_CODES[c][0]
    if 20 <= c <= 29:
        return "wig"
    if 40 <= c <= 49:
        return "high_speed"
    if 60 <= c <= 69:
        return "passenger"
    if 70 <= c <= 79:
        return "cargo"
    if 80 <= c <= 89:
        return "tanker"
    if 90 <= c <= 99 or 1 <= c <= 19 or 38 <= c <= 39 or 56 <= c <= 57:
        return "other"
    return "unknown"


def ship_type_label(code: int | float | None) -> str:
    """Libellé français détaillé d'un code numérique de type de navire."""
    if code is None or pd.isna(code):
        return "Inconnu"
    c = int(code)
    if c in _SPECIAL_CODES:
        return _SPECIAL_CODES[c][1]
    base = SHIP_CATEGORY_FR[ship_type_category(c)]
    suffix = {1: " (cat. X)", 2: " (cat. Y)", 3: " (cat. Z)", 4: " (cat. OS)"}.get(c % 10, "")
    return base + suffix if 20 <= c <= 99 else base


def decode_ship_type(raw: str | int | float | None) -> str:
    """Catégorie depuis un code numérique OU un libellé texte DMA."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return "unknown"
    text = str(raw).strip().lower()
    if text.replace(".", "", 1).isdigit():
        return ship_type_category(float(text))
    return DMA_SHIP_TYPE_TEXT.get(text, "other")


def decode_nav_status(raw: str | int | float | None) -> int:
    """Code 0-15 depuis un code numérique OU un libellé texte DMA (15 = inconnu)."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return 15
    text = str(raw).strip().lower()
    if text.replace(".", "", 1).isdigit():
        code = int(float(text))
        return code if 0 <= code <= 15 else 15
    for code, (en, _fr) in NAV_STATUS.items():
        if text == en:
            return code
    return NAV_STATUS_ALIASES.get(text, 15)


def nav_status_label(code: int | None) -> str:
    """Libellé français d'un code de statut de navigation."""
    if code is None or pd.isna(code):
        return NAV_STATUS[15][1]
    return NAV_STATUS.get(int(code), NAV_STATUS[15])[1]


def build_reference_codes() -> pd.DataFrame:
    """Table de référence ``ref_codes`` (domaine, valeur brute → code, catégorie, libellé).

    ``raw_value`` est en minuscules : la jointure SQL se fait sur
    ``LOWER(TRIM(valeur_source))``.
    """
    rows: list[dict] = []
    for code in range(0, 100):
        rows.append({"domain": "ship_type", "raw_value": str(code), "code": code,
                     "category": ship_type_category(code), "label_fr": ship_type_label(code)})
    for text, cat in DMA_SHIP_TYPE_TEXT.items():
        if text:
            rows.append({"domain": "ship_type", "raw_value": text, "code": None,
                         "category": cat, "label_fr": SHIP_CATEGORY_FR[cat]})
    for code, (en, fr) in NAV_STATUS.items():
        rows.append({"domain": "nav_status", "raw_value": str(code), "code": code,
                     "category": None, "label_fr": fr})
        rows.append({"domain": "nav_status", "raw_value": en, "code": code,
                     "category": None, "label_fr": fr})
    for text, code in NAV_STATUS_ALIASES.items():
        rows.append({"domain": "nav_status", "raw_value": text, "code": code,
                     "category": None, "label_fr": NAV_STATUS[code][1]})
    for cat, fr in SHIP_CATEGORY_FR.items():
        rows.append({"domain": "ship_category", "raw_value": cat, "code": None,
                     "category": cat, "label_fr": fr})
    df = pd.DataFrame(rows).drop_duplicates(["domain", "raw_value"])
    df["code"] = df["code"].astype("Int64")
    return df.reset_index(drop=True)

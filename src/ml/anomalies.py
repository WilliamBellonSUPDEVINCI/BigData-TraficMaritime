"""Bonus : détection d'anomalies de comportement (Isolation Forest).

Angle « sûreté maritime » : silences AIS en mer, arrêts hors zone d'escale,
vitesses erratiques, trajectoires inhabituelles. Une anomalie statistique
n'est PAS une infraction : c'est un signal à examiner par un opérateur.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ANOMALY_FEATURES = ["n_silences", "silence_max_h", "n_arrets_mer", "part_arret",
                    "vitesse_moy_kn", "vitesse_std_kn", "distance_km_jour", "escales_jour",
                    "n_mouillages", "attente_moy_h"]

_LABELS_FR = {
    "n_silences": "silences AIS fréquents", "silence_max_h": "long silence AIS en mer",
    "n_arrets_mer": "arrêts hors zone d'escale", "part_arret": "immobilité inhabituelle",
    "vitesse_moy_kn": "vitesse moyenne atypique", "vitesse_std_kn": "vitesse erratique",
    "distance_km_jour": "distance parcourue atypique", "escales_jour": "fréquence d'escales atypique",
    "n_mouillages": "mouillages répétés", "attente_moy_h": "attente très longue",
}


def detect_anomalies(feat: pd.DataFrame, cfg: dict, seed: int) -> pd.DataFrame:
    """Score d'anomalie par navire et les 2 variables les plus atypiques."""
    a = cfg["ml"]["anomalies"]
    df = feat[feat["n_points"] >= 30].copy()
    X = df[ANOMALY_FEATURES].fillna(0).to_numpy()
    Xs = StandardScaler().fit_transform(X)
    model = IsolationForest(n_estimators=a["n_estimators"], contamination=a["contamination"],
                            random_state=seed).fit(Xs)
    df["score_anomalie"] = -model.score_samples(Xs)          # plus haut = plus anormal
    df["is_anomalie"] = model.predict(Xs) == -1
    top = np.argsort(-np.abs(Xs), axis=1)[:, :2]
    df["motifs"] = [", ".join(_LABELS_FR[ANOMALY_FEATURES[j]] for j in row) for row in top]
    cols = ["mmsi", "ship_category", "score_anomalie", "is_anomalie", "motifs", *ANOMALY_FEATURES]
    return df[cols].sort_values("score_anomalie", ascending=False).reset_index(drop=True)

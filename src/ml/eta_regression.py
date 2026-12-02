"""Régression : temps restant avant l'arrivée au port (minutes).

Modèles comparés :

* **baseline physique** : distance au port / vitesse actuelle ;
* **Ridge** (régression linéaire régularisée) ;
* **Random Forest Regressor** ;
* **HistGradientBoostingRegressor**.

Découpage **temporel et groupé par trajet** : les escales sont triées par heure
d'arrivée et les dernières (``test_size``) forment le jeu de test. Tous les
points d'un même trajet (``escale_id``) sont donc du même côté, et le test est
postérieur à l'entraînement : aucune fuite d'information.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.transform.features import ETA_FEATURES_CAT, ETA_FEATURES_NUM, ETA_TARGET  # noqa: F401

log = logging.getLogger(__name__)
KMH_PER_KN = 1.852
DERIVED = ["eta_physique_min", "eta_physique_1h_min"]
NUM_FEATURES = ETA_FEATURES_NUM + DERIVED


def add_derived_features(df: pd.DataFrame, max_minutes: float) -> pd.DataFrame:
    """ETA « physiques » (distance / vitesse actuelle et / vitesse moyenne sur 1 h) comme variables."""
    out = df.copy()
    for col, speed in (("eta_physique_min", "sog"), ("eta_physique_1h_min", "sog_moy_1h")):
        v = np.maximum(out[speed].fillna(0).to_numpy(), 1.0) * KMH_PER_KN
        out[col] = np.clip(60 * out["dist_port_km"].to_numpy() / v, 0, max_minutes)
    return out


class PhysicalBaseline(BaseEstimator, RegressorMixin):
    """Temps restant = distance / vitesse actuelle (vitesse plancher ``min_speed_kn``)."""

    def __init__(self, min_speed_kn: float = 1.0, max_minutes: float = 1440.0) -> None:
        self.min_speed_kn = min_speed_kn
        self.max_minutes = max_minutes

    def fit(self, X: pd.DataFrame, y=None) -> "PhysicalBaseline":  # noqa: D401 - rien à apprendre
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        speed = np.maximum(X["sog"].fillna(0).to_numpy(), self.min_speed_kn) * KMH_PER_KN
        return np.clip(60 * X["dist_port_km"].to_numpy() / speed, 0, self.max_minutes)


def temporal_group_split(df: pd.DataFrame, test_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Indices train / test : les trajets arrivés en dernier constituent le test."""
    trips = df.groupby("escale_id")["arrival_ts"].first().sort_values()
    n_test = max(1, int(round(len(trips) * test_size)))
    test_trips = set(trips.index[-n_test:])
    is_test = df["escale_id"].isin(test_trips).to_numpy()
    return np.where(~is_test)[0], np.where(is_test)[0]


def _preprocessor(scale: bool) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ETA_FEATURES_CAT),
    ], verbose_feature_names_out=False)


def build_models(cfg: dict, seed: int) -> dict[str, object]:
    """Instancie les 4 modèles comparés (graines fixées)."""
    e = cfg["ml"]["eta"]
    max_min = 60 * e["max_hours_before_arrival"]
    return {
        "baseline_physique": PhysicalBaseline(max_minutes=max_min),
        "ridge": Pipeline([("prep", _preprocessor(scale=True)), ("model", Ridge(alpha=e["ridge_alpha"]))]),
        "random_forest": Pipeline([("prep", _preprocessor(scale=False)),
                                   ("model", RandomForestRegressor(random_state=seed, **e["random_forest"]))]),
        "hist_gradient_boosting": Pipeline([("prep", _preprocessor(scale=False)),
                                            ("model", HistGradientBoostingRegressor(random_state=seed, **e["hist_gb"]))]),
    }


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE (minutes), RMSE (minutes), R²."""
    return {"MAE_min": float(mean_absolute_error(y_true, y_pred)),
            "RMSE_min": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": float(r2_score(y_true, y_pred))}


@dataclass
class EtaResult:
    """Résultats de l'entraînement."""

    models: dict
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    best_model: str
    importance: pd.DataFrame
    cv: pd.DataFrame


def train_and_evaluate(df: pd.DataFrame, cfg: dict, seed: int) -> EtaResult:
    """Entraîne, évalue (test temporel groupé + CV groupée) et compare à l'ETA déclarée."""
    e = cfg["ml"]["eta"]
    df = df.dropna(subset=[ETA_TARGET, "dist_port_km"]).reset_index(drop=True)
    df = add_derived_features(df, 60 * e["max_hours_before_arrival"])
    X, y = df[NUM_FEATURES + ETA_FEATURES_CAT], df[ETA_TARGET].to_numpy()
    tr, te = temporal_group_split(df, e["test_size"])
    log.info("ETA : %s points (%s trajets) en train, %s points (%s trajets) en test",
             len(tr), df.loc[tr, "escale_id"].nunique(), len(te), df.loc[te, "escale_id"].nunique())

    models = build_models(cfg, seed)
    rows, preds, cv_rows = [], {}, []
    n_splits = min(e["n_splits_group_cv"], df.loc[tr, "escale_id"].nunique())
    for name, model in models.items():
        model.fit(X.iloc[tr], y[tr])
        p = model.predict(X.iloc[te])
        preds[name] = p
        rows.append({"modele": name, **metrics(y[te], p)})
        if name != "baseline_physique" and n_splits >= 2:
            scores = cross_val_score(model, X.iloc[tr], y[tr], groups=df.loc[tr, "escale_id"],
                                     cv=GroupKFold(n_splits=n_splits),
                                     scoring="neg_mean_absolute_error", n_jobs=1)
            cv_rows.append({"modele": name, "cv_MAE_min_moy": -scores.mean(), "cv_MAE_min_std": scores.std()})

    test = df.loc[te].reset_index(drop=True)
    has_decl = test["eta_declaree_min"].notna().to_numpy()
    if has_decl.sum() > 0:
        rows.append({"modele": "eta_declaree_navire",
                     **metrics(y[te][has_decl], test.loc[has_decl, "eta_declaree_min"].clip(lower=0))})
        for name in models:  # mêmes points, pour une comparaison équitable
            rows.append({"modele": f"{name} (points avec ETA déclarée)",
                         **metrics(y[te][has_decl], preds[name][has_decl])})
    table = pd.DataFrame(rows)
    table["n_test"] = [has_decl.sum() if "déclarée" in m or "eta_declaree" in m else len(te)
                       for m in table["modele"]]
    ranked = table[table["modele"].isin(models.keys())].sort_values("MAE_min")
    best = ranked.iloc[0]["modele"]

    pred_df = test[["escale_id", "mmsi", "port_id", "ts", "arrival_ts", "dist_port_km",
                    "ship_category", "eta_declaree_min", ETA_TARGET]].copy()
    for name, p in preds.items():
        pred_df[f"pred_{name}"] = np.round(p, 2)
    pred_df["modele_retenu"] = best
    pred_df["eta_predite"] = pred_df["ts"] + pd.to_timedelta(pred_df[f"pred_{best}"], unit="m")

    importance = _permutation_importance(models[best], X.iloc[te], y[te], seed)
    return EtaResult(models, table.round(4), pred_df, best, importance, pd.DataFrame(cv_rows).round(3))


def _permutation_importance(model, X: pd.DataFrame, y: np.ndarray, seed: int,
                            max_rows: int = 4000) -> pd.DataFrame:
    """Importance par permutation (variables d'origine, MAE en minutes)."""
    if len(X) > max_rows:
        idx = np.random.default_rng(seed).choice(len(X), max_rows, replace=False)
        X, y = X.iloc[idx], y[idx]
    r = permutation_importance(model, X, y, n_repeats=5, random_state=seed,
                               scoring="neg_mean_absolute_error", n_jobs=1)
    return pd.DataFrame({"variable": X.columns, "hausse_MAE_min": r.importances_mean,
                         "std": r.importances_std}).sort_values("hausse_MAE_min", ascending=False)


def error_by_distance(pred: pd.DataFrame, model: str, bins: list[float] | None = None) -> pd.DataFrame:
    """MAE par tranche de distance au port."""
    bins = bins or [0, 5, 10, 20, 40, 60, 100]
    d = pred.assign(err=(pred[f"pred_{model}"] - pred[ETA_TARGET]).abs(),
                    tranche=pd.cut(pred["dist_port_km"], bins=bins, include_lowest=True))
    return d.groupby("tranche", observed=True)["err"].agg(MAE_min="mean", n="size").reset_index()

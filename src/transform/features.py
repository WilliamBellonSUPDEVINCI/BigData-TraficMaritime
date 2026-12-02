"""Tables de features ML. Équivalent SQL : ``sql/08_features_ml.sql``.

* ``features_eta``     : points d'approche d'un port → minutes restantes avant l'arrivée ;
* ``features_navires`` : profil agrégé par navire (clustering K-Means, anomalies) ;
* ``features_arrets``  : points immobiles (clustering DBSCAN/HDBSCAN des zones d'arrêt).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.geo import angle_diff_deg, bearing_deg, haversine_km

ETA_FEATURES_NUM = ["dist_port_km", "sog", "cap_ecart_deg", "sog_moy_1h", "length", "draught",
                    "heure", "jour_semaine", "wave_height_m", "wind_speed_kn", "n_attente_port"]
ETA_FEATURES_CAT = ["ship_category", "port_id"]
ETA_TARGET = "minutes_restantes"


def rolling_mean_sog(pos: pd.DataFrame, window: str = "60min") -> pd.Series:
    """Vitesse moyenne sur l'heure précédente (fenêtre glissante temporelle par navire)."""
    d = pos.sort_values(["mmsi", "ts"], kind="stable")
    r = d.groupby("mmsi", sort=False).rolling(window, on="ts")["sog"].mean()
    return pd.Series(r.to_numpy(), index=d.index).reindex(pos.index)


def _count_waiting(feat: pd.DataFrame, stops: pd.DataFrame) -> np.ndarray:
    """Nombre d'AUTRES navires au mouillage devant le même port à l'instant ``ts``."""
    anch = stops[stops["kind"] == "mouillage"]
    out = np.zeros(len(feat), dtype=int)
    pos_idx = np.arange(len(feat))
    for port, sub in feat.groupby("port_id"):
        a = anch[anch["port_id"] == port]
        if a.empty:
            continue
        ts = sub["ts"].to_numpy()[:, None]
        active = (a["start_ts"].to_numpy()[None, :] <= ts) & (a["end_ts"].to_numpy()[None, :] >= ts) \
            & (a["mmsi"].to_numpy()[None, :] != sub["mmsi"].to_numpy()[:, None])
        out[pos_idx[feat.index.get_indexer(sub.index)]] = active.sum(axis=1)
    return out


def build_eta_features(pos: pd.DataFrame, escales: pd.DataFrame, stops: pd.DataFrame,
                       decl: pd.DataFrame, ports: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Points d'approche (≤ ``approach_radius_km``) avant chaque arrivée observée."""
    mc, pc = cfg["ml"]["eta"], cfg["ports"]
    p = pos[["mmsi", "ts", "lat", "lon", "sog", "cog", "ship_category", "length", "draught",
             "wave_height_m", "wind_speed_kn"]].copy()
    p["sog_moy_1h"] = rolling_mean_sog(p)
    calls = _with_prev_departure(escales)
    # Trajets complets uniquement : départ précédent observé, ou navire suivi depuis
    # au moins l'horizon de prédiction (sinon l'historique est tronqué par la fenêtre de données).
    first_seen = pos.groupby("mmsi")["ts"].min().rename("first_seen")
    calls = calls.merge(first_seen, on="mmsi", how="left")
    horizon = pd.Timedelta(hours=mc["max_hours_before_arrival"])
    calls = calls[calls["prev_departure_ts"].notna() | (calls["first_seen"] <= calls["arrival_ts"] - horizon)]
    calls = calls.drop(columns="first_seen")
    # Chaque position est rattachée à la PROCHAINE arrivée du même navire.
    p = pd.merge_asof(p.sort_values("ts"), calls.sort_values("arrival_ts"), left_on="ts",
                      right_on="arrival_ts", by="mmsi", direction="forward", allow_exact_matches=False)
    p = p.dropna(subset=["escale_id"])
    p = p[p["arrival_observed"].astype(bool)]
    p = p[p["prev_departure_ts"].isna() | (p["ts"] > p["prev_departure_ts"])]
    p["minutes_restantes"] = (p["arrival_ts"] - p["ts"]).dt.total_seconds() / 60
    p = p[(p["minutes_restantes"] >= mc["min_minutes_before_arrival"])
          & (p["minutes_restantes"] <= 60 * mc["max_hours_before_arrival"])]
    p = p.merge(ports[["port_id", "lat", "lon"]].rename(columns={"lat": "port_lat", "lon": "port_lon"}),
                on="port_id", how="left")
    p["dist_port_km"] = haversine_km(p["lat"], p["lon"], p["port_lat"], p["port_lon"])
    p = p[p["dist_port_km"] <= pc["approach_radius_km"]]
    # Sous-échantillonnage : 1 point toutes les N minutes par trajet.
    p = p.assign(_b=p["ts"].dt.floor(f"{mc['sample_every_min']}min")) \
        .sort_values(["escale_id", "ts"]).drop_duplicates(["escale_id", "_b"]).drop(columns="_b")
    p["cap_ecart_deg"] = angle_diff_deg(p["cog"], bearing_deg(p["lat"], p["lon"], p["port_lat"], p["port_lon"]))
    p["heure"] = p["ts"].dt.hour
    p["jour_semaine"] = p["ts"].dt.dayofweek
    p = p.reset_index(drop=True)
    p["n_attente_port"] = _count_waiting(p, stops)
    p = _declared_eta_minutes(p, decl, cfg["eta_check"])
    cols = ["escale_id", "mmsi", "port_id", "ts", "arrival_ts", "lat", "lon", "ship_category",
            *ETA_FEATURES_NUM, "eta_declaree_min", ETA_TARGET]
    return p[cols].sort_values(["arrival_ts", "escale_id", "ts"]).reset_index(drop=True)


def _with_prev_departure(escales: pd.DataFrame) -> pd.DataFrame:
    e = escales.sort_values(["mmsi", "arrival_ts"]).copy()
    e["prev_departure_ts"] = e.groupby("mmsi")["departure_ts"].shift()
    return e[["escale_id", "mmsi", "port_id", "arrival_ts", "prev_departure_ts", "arrival_observed"]]


def _declared_eta_minutes(feat: pd.DataFrame, decl: pd.DataFrame, ec: dict) -> pd.DataFrame:
    """Minutes jusqu'à l'ETA déclarée la plus récente (déclaration ≤ ``lookback_h``)."""
    d = decl.loc[decl["eta_declared"].notna(), ["mmsi", "ts", "eta_declared"]] \
        .rename(columns={"ts": "decl_ts"}).sort_values("decl_ts")
    f = pd.merge_asof(feat.sort_values("ts"), d, left_on="ts", right_on="decl_ts", by="mmsi",
                      direction="backward", tolerance=pd.Timedelta(hours=ec["lookback_h"]))
    m = (f["eta_declared"] - f["ts"]).dt.total_seconds() / 60
    f["eta_declaree_min"] = m.where(m.abs() <= 60 * ec["max_abs_gap_h"])
    return f.drop(columns=["decl_ts", "eta_declared"])


def build_vessel_features(pos: pd.DataFrame, escales: pd.DataFrame, stops: pd.DataFrame,
                          dark: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Profil de comportement agrégé par navire."""
    thr = cfg["stops"]["speed_threshold_kn"]
    p = pos.assign(moving=pos["sog"] >= thr, day=pos["ts"].dt.date)
    base = p.groupby("mmsi").agg(
        ship_category=("ship_category", "first"), length=("length", "first"),
        n_points=("ts", "size"), n_jours=("day", "nunique"),
        part_arret=("moving", lambda s: 1 - s.mean()),
        distance_km=("step_km", "sum"),
    )
    mv = p[p["moving"]].groupby("mmsi")["sog"].agg(vitesse_moy_kn="mean", vitesse_std_kn="std")
    esc = escales.groupby("mmsi").agg(n_escales=("escale_id", "size"), n_ports=("port_id", "nunique"),
                                      duree_escale_moy_h=("duration_h", "mean"),
                                      attente_moy_h=("wait_h", "mean"))
    st = stops.pivot_table(index="mmsi", columns="kind", values="stop_id", aggfunc="size", fill_value=0)
    st = st.reindex(columns=["mouillage", "arret_en_mer"], fill_value=0) \
        .rename(columns={"mouillage": "n_mouillages", "arret_en_mer": "n_arrets_mer"})
    dk = dark.groupby("mmsi").agg(n_silences=("gap_h", "size"), silence_max_h=("gap_h", "max"))
    out = base.join([mv, esc, st, dk]).reset_index()
    fill0 = ["n_escales", "n_ports", "duree_escale_moy_h", "attente_moy_h", "n_mouillages",
             "n_arrets_mer", "n_silences", "silence_max_h", "vitesse_moy_kn", "vitesse_std_kn"]
    out[fill0] = out[fill0].fillna(0)
    out["distance_km_jour"] = out["distance_km"] / out["n_jours"].clip(lower=1)
    out["escales_jour"] = out["n_escales"] / out["n_jours"].clip(lower=1)
    return out.round(4)


def build_stop_points(pos: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Points immobiles (SOG < seuil) pour la détection automatique des zones d'arrêt."""
    thr = cfg["stops"]["speed_threshold_kn"]
    s = pos.loc[pos["sog"] < thr, ["mmsi", "ts", "lat", "lon", "ship_category", "port_id",
                                    "dist_port_km", "in_port"]]
    return s.reset_index(drop=True)

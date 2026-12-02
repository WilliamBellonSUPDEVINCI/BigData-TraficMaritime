"""Clustering.

(a) **Zones d'escale et de mouillage** : DBSCAN ou HDBSCAN (distance
    haversine) sur les points immobiles, puis comparaison au référentiel des ports.
(b) **Profils de comportement des navires** : K-Means sur les features agrégées
    par navire ; k choisi par le coude (inertie) et le score de silhouette ;
    projection PCA 2D et interprétation automatique des clusters.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.utils.geo import EARTH_RADIUS_KM, haversine_km, nearest_point

log = logging.getLogger(__name__)

VESSEL_FEATURES = ["vitesse_moy_kn", "vitesse_std_kn", "part_arret", "escales_jour",
                   "n_ports", "distance_km_jour", "length", "attente_moy_h", "duree_escale_moy_h"]


# --------------------------------------------------------------------------- #
# (a) Zones d'arrêt
# --------------------------------------------------------------------------- #
def dedupe_stop_points(points: pd.DataFrame, cell_m: float) -> pd.DataFrame:
    """Un point par navire et par cellule d'environ ``cell_m`` mètres.

    Sans cette étape, un seul navire amarré plusieurs heures (des centaines de
    positions identiques) formerait à lui seul un cluster : une zone doit au
    contraire être fréquentée par plusieurs navires. Réduit aussi fortement le
    coût de HDBSCAN (complexité quasi quadratique).
    """
    deg_lat = cell_m / 111_195.0
    deg_lon = deg_lat / np.cos(np.radians(points["lat"].clip(-85, 85)))
    key = pd.DataFrame({"mmsi": points["mmsi"],
                        "a": np.floor(points["lat"] / deg_lat),
                        "b": np.floor(points["lon"] / deg_lon)})
    return points.loc[~key.duplicated()].reset_index(drop=True)


def cluster_stop_points(points: pd.DataFrame, cfg: dict, seed: int) -> pd.DataFrame:
    """Étiquette les points immobiles dédoublonnés (``zone_label`` = -1 pour le bruit)."""
    c = cfg["ml"]["clustering_zones"]
    pts = dedupe_stop_points(points.dropna(subset=["lat", "lon"]), c["dedup_cell_m"])
    if len(pts) > c["max_points"]:
        pts = pts.sample(c["max_points"], random_state=seed)
    X = np.radians(pts[["lat", "lon"]].to_numpy())
    if c["algorithm"] == "hdbscan":
        model = HDBSCAN(min_cluster_size=c["min_cluster_size"], min_samples=c["min_samples"],
                        metric="haversine", algorithm="ball_tree")
    else:
        model = DBSCAN(eps=c["dbscan_eps_km"] / EARTH_RADIUS_KM, min_samples=c["min_samples"],
                       metric="haversine", algorithm="ball_tree")
    labels = model.fit_predict(X)
    log.info("%s : %s zones, %.1f %% de bruit", c["algorithm"].upper(), len(set(labels) - {-1}),
             100 * (labels == -1).mean())
    return pts.assign(zone_label=labels).reset_index(drop=True)


def summarize_zones(labeled: pd.DataFrame, ports: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Une ligne par zone détectée, rapprochée du port de référence le plus proche."""
    z = labeled[labeled["zone_label"] >= 0]
    if z.empty:
        return pd.DataFrame()
    s = z.groupby("zone_label").agg(lat=("lat", "mean"), lon=("lon", "mean"),
                                    n_points=("mmsi", "size"), n_navires=("mmsi", "nunique"),
                                    type_dominant=("ship_category", lambda x: x.mode().iat[0])).reset_index()
    spread = z.merge(s[["zone_label", "lat", "lon"]], on="zone_label", suffixes=("", "_c"))
    spread["d"] = haversine_km(spread["lat"], spread["lon"], spread["lat_c"], spread["lon_c"])
    s = s.merge(spread.groupby("zone_label")["d"].quantile(0.9).rename("rayon_p90_km").reset_index(),
                on="zone_label")
    idx, dist = nearest_point(s["lat"], s["lon"], ports["lat"], ports["lon"])
    s["port_proche"] = ports["port_id"].to_numpy()[idx]
    s["dist_port_km"] = dist
    radius = ports["radius_km"].to_numpy()[idx]
    s["type_zone"] = np.select(
        [dist <= radius + 1.0, dist <= cfg["ports"]["anchorage_radius_km"]],
        ["port_reference", "mouillage_proche_port"], default="zone_hors_referentiel")
    return s.round(4)


def port_recall(zones: pd.DataFrame, labeled: pd.DataFrame, ports: pd.DataFrame) -> pd.DataFrame:
    """Pour chaque port ayant des points immobiles : retrouvé par une zone détectée ?"""
    used = labeled[labeled["in_port"]].groupby("port_id").size().rename("points_immobiles")
    found = zones[zones["type_zone"] == "port_reference"].groupby("port_proche")["zone_label"] \
        .nunique().rename("zones_detectees")
    out = ports[["port_id", "port_name"]].set_index("port_id").join(used, how="inner").join(found)
    out["zones_detectees"] = out["zones_detectees"].fillna(0).astype(int)
    out["retrouve"] = out["zones_detectees"] > 0
    return out.reset_index()


# --------------------------------------------------------------------------- #
# (b) Profils de navires
# --------------------------------------------------------------------------- #
@dataclass
class VesselClustering:
    """Résultats du K-Means sur les profils de navires."""

    k: int
    scores: pd.DataFrame
    assignments: pd.DataFrame
    profiles: pd.DataFrame
    pca_variance: np.ndarray
    model: KMeans
    scaler: StandardScaler


def choose_k(Xs: np.ndarray, k_range: tuple[int, int], seed: int) -> pd.DataFrame:
    """Inertie (coude) et silhouette pour chaque k."""
    rows = []
    for k in range(k_range[0], k_range[1] + 1):
        if k >= len(Xs):
            break
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Xs)
        sil = silhouette_score(Xs, km.labels_, sample_size=min(len(Xs), 5000), random_state=seed)
        rows.append({"k": k, "inertie": km.inertia_, "silhouette": sil})
    return pd.DataFrame(rows)


def name_clusters(profiles: pd.DataFrame, overall: pd.Series, dominant: dict[int, str]) -> dict[int, str]:
    """Interprétation automatique d'un profil moyen par rapport à la flotte entière.

    Règles appliquées dans l'ordre (la première qui s'applique l'emporte) :
    attente au mouillage nettement supérieure à la moyenne → attente prolongée ;
    immobile ≥ 80 % du temps → à quai (avec escales) ou stationnaire (sans) ;
    escales fréquentes en mouvement → ferries (passagers) ou caboteurs ;
    peu d'escales et longue distance → transit ; sinon trafic régional.
    """
    names: dict[int, str] = {}
    for cl, p in profiles.iterrows():
        if p["attente_moy_h"] >= max(2.0, 3 * overall["attente_moy_h"]):
            label = "Navires en attente prolongée (mouillage)"
        elif p["part_arret"] >= 0.8:
            label = "Navires à quai (longues escales)" if p["escales_jour"] >= 0.5 \
                else "Navires stationnaires hors escale"
        elif p["escales_jour"] >= 1 and p["part_arret"] < 0.6:
            label = "Ferries / navettes régulières" if dominant.get(cl) == "passenger" \
                else "Caboteurs à escales fréquentes"
        elif p["escales_jour"] < 0.2 and p["distance_km_jour"] >= overall["distance_km_jour"]:
            label = "Navires en transit / long cours"
        else:
            label = "Trafic régional"
        names[cl] = label
    seen: dict[str, int] = {}
    for cl in sorted(names):  # libellés uniques
        base = names[cl]
        seen[base] = seen.get(base, 0) + 1
        if seen[base] > 1:
            names[cl] = f"{base} ({seen[base]})"
    return names


def cluster_vessels(feat: pd.DataFrame, cfg: dict, seed: int) -> VesselClustering:
    """K-Means sur les profils ; k imposé ou meilleur score de silhouette."""
    c = cfg["ml"]["clustering_vessels"]
    df = feat[feat["n_points"] >= 30].copy()        # navires suffisamment observés
    df["length"] = df["length"].fillna(df["length"].median())
    X = df[VESSEL_FEATURES].fillna(0).to_numpy()
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    scores = choose_k(Xs, tuple(c["k_range"]), seed)
    k = int(c["k_forced"] or scores.sort_values("silhouette", ascending=False).iloc[0]["k"])
    km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Xs)
    pca = PCA(n_components=2, random_state=seed).fit(Xs)
    pc = pca.transform(Xs)
    df["cluster"] = km.labels_
    df["pc1"], df["pc2"] = pc[:, 0], pc[:, 1]
    profiles = df.groupby("cluster")[VESSEL_FEATURES].mean()
    dominant = df.groupby("cluster")["ship_category"].agg(lambda s: s.mode().iat[0])
    names = name_clusters(profiles, df[VESSEL_FEATURES].mean(), dominant.to_dict())
    df["profil"] = df["cluster"].map(names)
    profiles = profiles.assign(n_navires=df.groupby("cluster").size(), type_dominant=dominant,
                               profil=pd.Series(names)).reset_index()
    log.info("K-Means : k=%s, silhouette=%.3f", k, scores.set_index("k").loc[k, "silhouette"])
    return VesselClustering(k, scores, df[["mmsi", "ship_category", "cluster", "profil", "pc1", "pc2",
                                           *VESSEL_FEATURES]],
                            profiles.round(3), pca.explained_variance_ratio_, km, scaler)

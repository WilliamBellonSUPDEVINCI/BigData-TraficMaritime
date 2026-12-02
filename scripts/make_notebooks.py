"""Génère les notebooks de ``notebooks/`` (source unique, relue en revue de code).

Usage : ``python scripts/make_notebooks.py``. Les notebooks restent de simples
orchestrateurs : toute la logique est dans ``src/`` et ``sql/``.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SETUP = '''# === 0. Installation, clonage du dépôt et authentification ===
import os, sys, subprocess
from pathlib import Path

REPO_URL = "https://github.com/WilliamBellonSUPDEVINCI/BigData-TraficMaritime.git"  # même valeur que config.yaml
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    repo = Path("/content/BigData-TraficMaritime")
    if not repo.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(repo)], check=True)
    os.chdir(repo)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
else:  # exécution locale : se placer à la racine du dépôt
    while not Path("config/config.yaml").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

import pandas as pd
from src.config import export_secrets_to_env, load_config, zone, path
export_secrets_to_env()                     # Secrets Colab → GCP_PROJECT_ID, BQ_LOCATION, BQ_MODE
cfg = load_config()

from src.utils.logging_utils import setup_logging, new_run_id
from src.utils.bq_client import Warehouse, authenticate
from src.utils.connectivity import load_runtime
setup_logging(log_dir=path(cfg, "logs_dir"))
if IN_COLAB and os.environ.get("GCP_PROJECT_ID"):
    authenticate()                           # compte Google (Colab) ; en local : ADC / compte de service
wh = Warehouse.from_config(cfg)
runtime = load_runtime()
Z = zone(cfg)
print(f"Zone : {Z['label']} | entrepôt : {wh.mode} ({wh.reason})")'''


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


NOTEBOOKS: dict[str, list] = {}

# --------------------------------------------------------------------------- #
NOTEBOOKS["00_setup_connectivite.ipynb"] = [
    md("""
# 00 · Mise en place et test de connectivité

Ce notebook vérifie, **avant tout traitement**, que chaque source répond réellement :

| Source | Critère de succès |
|---|---|
| AISStream (WebSocket) | connexion + abonnement + **au moins un message reçu en 30 s** |
| DMA / NOAA (batch) | **HTTP 200** sur le premier fichier quotidien attendu |
| Open-Meteo | **HTTP 200** sur l'API marine et l'API vent |
| World Port Index | **HTTP 200** (repli : CSV versionné) |
| BigQuery | requête `SELECT 1` + détection **Sandbox / facturation** |

Un 403, un 404 ou un timeout est un **échec** : la source passe en **mode fallback**
(échantillon local `data/sample/`). L'état est mémorisé pour les notebooks suivants.

**Prérequis Colab** : Secrets (icône 🔑) `AISSTREAM_API_KEY`, `GCP_PROJECT_ID`, éventuellement `BQ_LOCATION` (EU) et `BQ_MODE` (auto).
"""),
    code(SETUP),
    md("## 1. Tests de connectivité"),
    code('''from src.utils.connectivity import run_connectivity
status, runtime = run_connectivity(cfg, wh.mode, wh.reason)
status'''),
    md("""
## 2. Mode BigQuery détecté

* **sandbox** — projet sans facturation : ni DML, ni streaming, tables expirant après 60 jours.
  Chargements par *load jobs* parquet ; dédoublonnage par `CREATE OR REPLACE TABLE ... QUALIFY ROW_NUMBER() ... = 1` ;
  tables de positions partitionnées par date d'ingestion (une partition datée de plus de 60 jours expirerait aussitôt) ;
  copie parquet des tables clés sur Google Drive.
* **billing** — facturation activée (reste gratuit dans le free tier : 1 To de requêtes, 10 Go de stockage par mois) :
  staging puis `MERGE` sur la clé métier ; partition par `position_date` avec filtre de partition obligatoire.
* **local** — BigQuery indisponible : entrepôt parquet local, même pipeline en pandas.
"""),
    code('''print("Mode retenu :", wh.mode, "→", wh.reason)
if wh.is_bigquery:
    for ds in wh.datasets.values():
        print(f"  dataset {wh.project}.{ds} prêt ({wh.location})")
    print("Partitionnement des positions :", wh.partition_ddl("clean", "positions").replace(chr(10), " | "))
    print("Garde-fou : maximum_bytes_billed =", f"{cfg['bigquery']['maximum_bytes_billed']:,}".replace(",", " "), "octets")'''),
    md("## 3. Configuration active (sans secret)"),
    code('''import pandas as pd
pd.DataFrame({
    "paramètre": ["zone", "bounding box", "ports cibles", "source batch", "période batch",
                  "capture temps réel", "vidage du tampon", "types de navires"],
    "valeur": [Z["label"], Z["bounding_boxes"], ", ".join(Z["target_ports"]), Z["batch_source"],
               f"{cfg['batch']['start_date']} + {cfg['batch']['n_days']} jours",
               f"{cfg['aisstream']['capture_minutes']} min", f"{cfg['aisstream']['flush_interval_s']} s",
               ", ".join(cfg["batch"]["ship_categories"])]})'''),
]

# --------------------------------------------------------------------------- #
NOTEBOOKS["01a_extraction_batch.ipynb"] = [
    md("""
# 01a · Extraction — batch layer (historique AIS + référentiels)

1. Téléchargement des fichiers AIS quotidiens **DMA** (`aisdk-AAAA-MM-JJ.zip`, ~550 Mo zippé, ~15 M lignes) ou NOAA ;
2. lecture **par morceaux** dans le zip, filtrage **zone + navires** et **1 position / minute / navire** *avant* chargement ;
3. conversion en parquet puis *load job* vers `ais_raw.positions_hist` (colonnes `_source`, `_ingested_at`, `_run_id`) ;
4. référentiel des ports (World Port Index + CSV) et météo marine horaire (Open-Meteo) ;
5. journal des chargements et **watermark** dans `ais_raw._load_log` (un jour déjà chargé n'est pas retéléchargé).

En mode fallback, l'échantillon réel `data/sample/dma_positions_sample.parquet` (DMA du 20/02/2025, déjà filtré) est chargé.
"""),
    code(SETUP),
    code('''from src.extract.jobs import run_batch, run_reference
run_id = new_run_id("batch")
online_batch = runtime["batch"]
print("Batch :", "téléchargement DMA/NOAA" if online_batch else "FALLBACK échantillon local", "| run", run_id)
batch_stats = run_batch(wh, cfg, run_id, online=online_batch)
batch_stats'''),
    md("Volumétrie : lignes lues → dans la zone → conservées après sous-échantillonnage et filtre de type."),
    code('''ref_counts = run_reference(wh, cfg, run_id, runtime)
ref_counts'''),
    code('''log_df = wh.read("raw", "_load_log", columns=["run_id", "source", "target_table", "rows_loaded",
                                               "min_ts", "max_ts", "warehouse_mode", "status"])
log_df.sort_values("max_ts").tail(10)'''),
    code('''ports = wh.read("raw", "ports")
print(len(ports), "ports dans le référentiel")
ports.head(10)'''),
]

# --------------------------------------------------------------------------- #
NOTEBOOKS["01b_extraction_speed.ipynb"] = [
    md("""
# 01b · Extraction — speed layer (AISStream temps réel)

* Connexion à `wss://stream.aisstream.io/v0/stream` et **abonnement envoyé immédiatement** (moins de 3 s exigées) ;
* messages `PositionReport` (positions) et `ShipStaticData` (nom, type, dimensions, tirant d'eau, destination, ETA) ;
* **tampon mémoire vidé toutes les 60 s** → fichier parquet → *load job* vers `ais_raw.positions_live` / `ais_raw.ship_static`
  (pas de streaming insert, compatible Sandbox) ;
* capture **bornée** (`aisstream.capture_minutes`) et **reconnexion automatique** avec backoff exponentiel.

En fallback (pas de clé, service indisponible), l'échantillon `data/sample/aisstream_sample.jsonl.gz` est **rejoué avec le même code**
(aplatissement, micro-batchs, chargement). Cet échantillon est reconstruit au format AISStream à partir de la dernière heure
du fichier DMA réel : ce n'est pas une capture AISStream.
"""),
    code(SETUP),
    code('''from src.extract.jobs import run_live, staging_files

shown = []
def afficher(row):
    """Affiche les 15 premiers messages reçus (preuve de réception en direct)."""
    if len(shown) < 15:
        shown.append(row)
        print(f"{row['ts']:%H:%M:%S} MMSI {row['mmsi']}  "
              + (f"{row['lat']:.4f}, {row['lon']:.4f}  SOG {row['sog']} nd" if "lat" in row
                 else f"STATIQUE {row.get('name')} type {row.get('ship_type_raw')} → {row.get('destination')}"))

run_id = new_run_id("speed")
online = runtime["aisstream"]
print("Speed layer :", f"capture AISStream {cfg['aisstream']['capture_minutes']} min" if online
      else "FALLBACK rejeu de l'échantillon", "| run", run_id)
stats, counts = await run_live(wh, cfg, run_id, online, on_message=afficher)
print(stats)
print("Lignes chargées :", counts)'''),
    code('''files = staging_files(cfg)
print(len(files), "micro-batchs parquet écrits dans", cfg["aisstream"]["staging_dir"])
live = wh.read("raw", "positions_live", columns=["ts", "mmsi", "lat", "lon", "sog", "cog", "heading", "ship_name"])
print(f"{len(live):,} positions live, {live['mmsi'].nunique()} navires, de {live['ts'].min()} à {live['ts'].max()}")
live.sort_values("ts").tail(5)'''),
]

# --------------------------------------------------------------------------- #
NOTEBOOKS["02_traitement_bigquery.ipynb"] = [
    md("""
# 02 · Traitement dans BigQuery (nettoyage, trajectoires, escales, indicateurs)

Les scripts SQL **versionnés et numérotés** de `sql/` sont exécutés dans l'ordre depuis Colab (`google-cloud-bigquery`),
avec des **paramètres de requête typés** issus de `config.yaml` (aucun seuil en dur dans le SQL) et un
`maximum_bytes_billed` sur chaque requête. Toutes les lectures des tables de positions filtrent la partition.

| Script | Rôle |
|---|---|
| `00_tables_brutes.sql` | création des tables brutes manquantes |
| `01_harmonisation.sql` | schéma commun DMA/NOAA + AISStream, décodage via `ref_codes` |
| `02_nettoyage.sql` | MMSI invalides, lat 91 / lon 181, SOG 102.3, COG 360, heading 511, doublons, sauts > 50 nd |
| `03_navires.sql` | dernière valeur connue par MMSI |
| `04_enrichissement.sql` | port le plus proche (`ST_DISTANCE`), météo, segments (> 30 min) |
| `05_trajectoires.sql` | distance, vitesse moyenne, silences AIS > 2 h en mer |
| `06_escales.sql` | arrêts (SOG < 0,5 nd ≥ 20 min), escales, mouillages, attente, écart ETA |
| `07_indicateurs.sql` | KPI par port / jour / heure, vitesses, densité, ETA |
| `08_features_ml.sql` | tables `ais_ml.features_*` |
| `09_controles_qualite.sql` | contrôles qualité → `ais_clean._dq_results` |

En mode local (fallback), **les mêmes étapes** sont exécutées par les fonctions pandas de `src/transform/` (testées par `pytest`).
"""),
    code(SETUP),
    code('''from src.pipeline import run_processing, volumes, data_date_range
run_id = new_run_id("traitement")
dq = run_processing(wh, cfg, run_id)
dq'''),
    md("## Contrôles qualité"),
    code('''print(dq["status"].value_counts().to_string())
dq[dq["check_name"].str.startswith("rejet_")][["check_name", "metric_value", "threshold", "status"]]'''),
    md("## Volumétrie par table (métadonnées, aucun octet facturé)"),
    code('''vol = volumes(wh)
vol.to_csv(path(cfg, "tables_dir") / "volumes.csv", index=False)
vol'''),
    md("## Exemple de requête géographique : navires à moins de 10 km de Copenhague"),
    code('''start, end = data_date_range(wh)
if wh.is_bigquery:
    sql = f"""
    SELECT p.mmsi, ANY_VALUE(p.ship_category) AS type, COUNT(*) AS n_positions,
           ROUND(MIN(ST_DISTANCE(ST_GEOGPOINT(p.lon, p.lat), ST_GEOGPOINT(port.lon, port.lat))) / 1000, 2) AS dist_min_km
    FROM `{wh.fq("clean", "positions")}` AS p
    JOIN `{wh.fq("raw", "ports")}` AS port ON port.port_id = @port
    WHERE p.position_date BETWEEN @start AND @end            -- filtre de partition
      AND ST_DWITHIN(ST_GEOGPOINT(p.lon, p.lat), ST_GEOGPOINT(port.lon, port.lat), 10000)
    GROUP BY p.mmsi ORDER BY n_positions DESC LIMIT 15"""
    near = wh.query(sql, params={"port": "DKCPH", "start": start, "end": end})
else:
    from src.utils.geo import haversine_km
    pos = wh.read("clean", "positions", columns=["mmsi", "ship_category", "lat", "lon"])
    cph = wh.read("raw", "ports", filters=[("port_id", "=", "DKCPH")]).iloc[0]
    pos["d"] = haversine_km(pos["lat"], pos["lon"], cph["lat"], cph["lon"])
    near = (pos[pos["d"] <= 10].groupby("mmsi").agg(type=("ship_category", "first"), n_positions=("d", "size"),
            dist_min_km=("d", "min")).round(2).sort_values("n_positions", ascending=False).head(15).reset_index())
near'''),
    md("## Aperçu des escales détectées"),
    code('''esc = wh.read("clean", "escales")
print(f"{len(esc)} escales, dont {int((esc['wait_h'] > 0).sum())} précédées d'une attente au mouillage")
esc.sort_values("arrival_ts").head(10)'''),
    code('''# Mode Sandbox : copie parquet des tables clés sur Google Drive (les tables expirent après 60 jours)
if wh.mode == "sandbox" and IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    print(wh.backup_to_drive())
else:
    print("Sauvegarde Drive non nécessaire (mode", wh.mode + ")")'''),
]

# --------------------------------------------------------------------------- #
NOTEBOOKS["03_visualisation.ipynb"] = [
    md("""
# 03 · Visualisation

Lecture des tables depuis BigQuery (ou l'entrepôt local), puis génération des graphiques avec `matplotlib` (PNG)
et `plotly` (HTML interactif pour les cartes). Tous les fichiers sont exportés dans `outputs/figures/`.
Palette : couleurs fixes par type de navire (cargo = bleu, tanker = orange, passagers = aqua), validée pour le daltonisme ;
magnitudes en une seule teinte (bleu clair → foncé).
"""),
    code(SETUP),
    code('''from IPython.display import Image, display
from src.pipeline import data_date_range
from src.viz import charts, maps
from src.viz.workflow_diagram import draw_workflow

FIG = path(cfg, "figures_dir")
TAB = path(cfg, "tables_dir")
start, end = data_date_range(wh)
bbox = Z["bounding_boxes"][0]
targets = Z["target_ports"]
ports = wh.read("raw", "ports")
vessels = wh.read("clean", "navires")
part = [("position_date", ">=", start), ("position_date", "<=", end)]   # filtre de partition
display(Image(draw_workflow(FIG)))'''),
    md("## 1. Carte de densité du trafic"),
    code('''grid = wh.read("clean", "kpi_densite_grille")
out = maps.density_map(grid, ports, targets, bbox, cfg["zone"]["grid_resolution_deg"], FIG)
display(Image(out[0]))'''),
    md("## 2. Trajectoires de navires représentatifs (couleur = vitesse)"),
    code('''traj = wh.read("clean", "trajectoires")
mmsis = maps.pick_representative_vessels(traj, n_per_cat=2)
pos_sel = wh.read("clean", "positions", columns=["mmsi", "ts", "lat", "lon", "sog", "segment_id"],
                  filters=part + [("mmsi", "in", mmsis)])
out = maps.trajectories_map(pos_sel, vessels, mmsis, ports, targets, bbox, FIG)
display(Image(out[0]))'''),
    md("## 3. Instantané « live » (speed layer)"),
    code('''live = wh.read("clean", "positions", columns=["mmsi", "ts", "lat", "lon", "sog", "cog", "heading",
                                              "ship_category", "_source"], filters=part)
live = live[live["_source"].str.startswith("aisstream")]
live = live[live["ts"] >= live["ts"].max() - pd.Timedelta(minutes=15)].merge(vessels[["mmsi", "name"]], on="mmsi", how="left")
suffix = "" if runtime["aisstream"] else " (rejeu de l'échantillon)"
out = maps.live_snapshot_map(live, ports, targets, bbox, FIG, title_suffix=suffix)
display(Image(out[0]))'''),
    md("## 4. Activité horaire et hebdomadaire des ports cibles"),
    code('''hourly = wh.read("clean", "kpi_port_heure")
display(Image(charts.port_activity(hourly, ports, targets, FIG)))'''),
    md("## 5. Distribution des vitesses par type de navire"),
    code('''sog = wh.read("clean", "positions", columns=["sog", "ship_category"],
              filters=part + [("sog", ">=", cfg["stops"]["speed_threshold_kn"])])
display(Image(charts.speed_by_type(sog, cfg["stops"]["speed_threshold_kn"], FIG)))'''),
    md("## 6. Temps d'attente au mouillage par port"),
    code('''esc = wh.read("clean", "escales")
display(Image(charts.waiting_by_port(esc, FIG)))'''),
    md("## 7. Écart ETA déclarée / arrivée réelle"),
    code('''p = charts.eta_gap(esc, FIG)
display(Image(p)) if p else print("Aucune escale avec ETA déclarée exploitable")
wh.read("clean", "kpi_eta")'''),
    md("## 8. Tableau de synthèse par port (CSV + image)"),
    code('''summary, csv_path, png_path = charts.port_summary_table(esc, targets, TAB, FIG)
display(Image(png_path))
summary'''),
    code('''print("Fichiers générés :")
for f in sorted(FIG.glob("0*.*")):
    print(" ", f.name)'''),
]

# --------------------------------------------------------------------------- #
NOTEBOOKS["04_machine_learning.ipynb"] = [
    md("""
# 04 · Machine learning

1. **Régression** — temps restant avant l'arrivée au port à partir d'une position en approche :
   baseline physique (distance / vitesse), Ridge, Random Forest, HistGradientBoosting.
   Découpage **temporel et groupé par trajet** (aucun trajet à la fois en train et en test), métriques MAE (min), RMSE, R²,
   comparaison avec l'**ETA déclarée** par les navires, importance des variables par permutation.
2. **Clustering (a)** — détection automatique des zones d'escale et de mouillage (HDBSCAN, distance haversine)
   comparée au référentiel des ports.
3. **Clustering (b)** — profils de comportement des navires (K-Means, coude + silhouette, PCA 2D, interprétation).
4. **Bonus** — détection d'anomalies (Isolation Forest), angle sûreté maritime.

Graines fixées (`project.random_seed`), modèles sauvegardés avec `joblib` dans `outputs/models/`, résultats réécrits dans `ais_ml`.
"""),
    code(SETUP),
    code('''import joblib, numpy as np, pandas as pd
from IPython.display import Image, display
from src.ml import anomalies, clustering, eta_regression as er
from src.viz import charts, maps

SEED = cfg["project"]["random_seed"]
np.random.seed(SEED)
FIG, TAB, MOD = path(cfg, "figures_dir"), path(cfg, "tables_dir"), path(cfg, "models_dir")
ports = wh.read("raw", "ports")'''),
    md("## 1. Régression : temps restant avant l'arrivée"),
    code('''feat = wh.read("ml", "features_eta")
print(f"{len(feat):,} points d'approche, {feat['escale_id'].nunique()} trajets, {feat['port_id'].nunique()} ports")
res = er.train_and_evaluate(feat, cfg, SEED)
res.metrics.to_csv(TAB / "metriques_eta.csv", index=False)
print("Modèle retenu :", res.best_model)
res.metrics'''),
    code('''res.cv  # validation croisée groupée par trajet (GroupKFold) sur l'entraînement'''),
    code('''display(Image(charts.pred_vs_actual(res.predictions, res.best_model, FIG)))
bins = {m: er.error_by_distance(res.predictions, m) for m in res.models}
display(Image(charts.error_by_distance_chart(bins[res.best_model], FIG, bins)))
display(Image(charts.importance_chart(res.importance, res.best_model, FIG)))'''),
    code('''for name, model in res.models.items():
    joblib.dump(model, MOD / f"eta_{name}.joblib")
wh.write(res.predictions, "ml", "predictions_eta", how="replace")
res.predictions.head()'''),
    md("## 2. Clustering (a) : zones d'escale et de mouillage détectées automatiquement"),
    code('''stop_pts = wh.read("ml", "features_arrets")
labeled = clustering.cluster_stop_points(stop_pts, cfg, SEED)
zones = clustering.summarize_zones(labeled, ports, cfg)
recall = clustering.port_recall(zones, labeled, ports)
print(zones["type_zone"].value_counts().to_string())
print(f"Ports du référentiel retrouvés : {recall['retrouve'].sum()} / {len(recall)}")
wh.write(zones, "ml", "clusters_zones", how="replace")
zones.to_csv(TAB / "zones_arret.csv", index=False)
display(Image(maps.stop_zones_map(labeled, zones, ports, Z["bounding_boxes"][0], FIG)[0]))
recall'''),
    md("## 3. Clustering (b) : profils de comportement des navires (K-Means)"),
    code('''vfeat = wh.read("ml", "features_navires")
vc = clustering.cluster_vessels(vfeat, cfg, SEED)
display(Image(charts.k_selection_chart(vc.scores, vc.k, FIG)))
display(Image(charts.pca_clusters_chart(vc.assignments, vc.pca_variance, FIG)))
joblib.dump({"kmeans": vc.model, "scaler": vc.scaler}, MOD / "kmeans_profils.joblib")
wh.write(vc.assignments, "ml", "clusters_navires", how="replace")
vc.profiles.to_csv(TAB / "profils_navires.csv", index=False)
vc.profiles'''),
    md("""
**Lecture des profils** : chaque cluster est nommé automatiquement à partir de son profil moyen
(fréquence d'escales, part du temps à l'arrêt, distance parcourue, taille). Les noms sont à valider à la lecture
du tableau ci-dessus : ferries / navettes (escales fréquentes), navires en attente prolongée (temps à l'arrêt et attente élevés),
navires de transit (distance élevée, peu d'escales), etc.
"""),
    md("## 4. Bonus : comportements atypiques (Isolation Forest)"),
    code('''anom = anomalies.detect_anomalies(vfeat, cfg, SEED)
wh.write(anom, "ml", "anomalies", how="replace")
display(Image(charts.anomalies_chart(anom, FIG)))
anom.head(10)'''),
    md("""
> Une anomalie statistique **n'est pas une infraction** : silences AIS (zones de couverture terrestre limitée),
> arrêts hors port (attente météo, pêche, avarie) ont souvent une explication légitime. Ce score sert à prioriser
> l'examen par un opérateur de surveillance maritime.
"""),
]


def main() -> None:
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.cells = cells
        nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"},
                       "colab": {"provenance": [], "toc_visible": True}}
        nbf.write(nb, NB_DIR / name)
        print("écrit", name)


if __name__ == "__main__":
    main()

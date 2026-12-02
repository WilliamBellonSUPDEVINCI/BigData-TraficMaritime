# Trafic maritime AIS — escales, attentes devant les ports et prédiction des ETA

Projet Data & IA (M2 Big Data & IA) : pipeline **100 % code** (Python + SQL) exécuté dans
**Google Colab** avec **Google BigQuery** comme entrepôt analytique. On y analyse le trafic
des navires dans les **détroits danois et à l'entrée de la Baltique** à partir des messages
AIS, on détecte automatiquement les **escales** et les **zones d'attente au mouillage**, et on
**prédit le temps restant avant l'arrivée au port**.

![Schéma du workflow](outputs/figures/00_schema_workflow.png)

---

## Sommaire

1. [Contexte et problématique](#1-contexte-et-problématique)
2. [L'AIS en bref](#2-lais-en-bref)
3. [Choix techniques : Google Colab + BigQuery, 100 % code](#3-choix-techniques--google-colab--bigquery-100--code)
4. [Architecture et workflow](#4-architecture-et-workflow)
5. [Sources de données et endpoints](#5-sources-de-données-et-endpoints)
6. [Les deux modes BigQuery (Sandbox / facturation)](#6-les-deux-modes-bigquery-sandbox--facturation)
7. [Volumes traités](#7-volumes-traités)
8. [Dictionnaire de données](#8-dictionnaire-de-données)
9. [Procédure d'exécution pas à pas](#9-procédure-dexécution-pas-à-pas)
10. [Visualisations](#10-visualisations)
11. [Résultats du machine learning](#11-résultats-du-machine-learning)
12. [Qualité, tests et vérifications](#12-qualité-tests-et-vérifications)
13. [Limites et pistes d'amélioration](#13-limites-et-pistes-damélioration)
14. [Arborescence du dépôt](#14-arborescence-du-dépôt)
15. [Conditions d'utilisation des données](#15-conditions-dutilisation-des-données)

---

## 1. Contexte et problématique

Le transport maritime achemine **l'essentiel du commerce mondial en volume** (environ 80 %
selon la CNUCED). Deux questions pèsent directement sur la chaîne logistique :

* **l'attente devant les ports** : un navire au mouillage immobilise une cargaison, consomme du
  carburant et décale toute la planification portuaire ;
* **la fiabilité des heures d'arrivée prévues (ETA)** : l'ETA est saisie à la main par
  l'équipage dans le transpondeur AIS ; elle est souvent approximative, rarement mise à jour, parfois absente.

Le projet répond à trois questions à partir des données AIS publiques :

1. *Où et combien de temps les navires s'arrêtent-ils ?* (escales, mouillages, temps d'attente)
2. *Peut-on prédire l'heure d'arrivée mieux que l'ETA déclarée par le navire ?*
3. *Quels comportements types (et atypiques) observe-t-on dans la flotte ?*

## 2. L'AIS en bref

L'**Automatic Identification System** est un système radio VHF obligatoire pour les navires de
plus de 300 tonneaux en navigation internationale et pour tous les navires à passagers
(convention SOLAS). Chaque navire diffuse automatiquement :

| Type de message | Contenu | Fréquence |
|---|---|---|
| **Position** (messages 1, 2, 3, 18) | MMSI, latitude, longitude, vitesse fond (SOG), route fond (COG), cap (heading), statut de navigation | 2 à 10 s en route, 3 min au mouillage |
| **Données statiques et de voyage** (message 5, 24) | nom, indicatif, IMO, type de navire, dimensions, tirant d'eau, **destination**, **ETA** | toutes les 6 min |

Le **MMSI** (9 chiffres) identifie l'émetteur ; ses 3 premiers chiffres (MID) indiquent le pavillon.
Les positions sont mesurées par GPS ; les données de voyage (destination, ETA) sont **déclaratives**.
Les messages sont captés par des stations côtières (AIS terrestre, portée ~40 milles nautiques)
et par satellite.

Valeurs conventionnelles « non disponibles », traitées au nettoyage : latitude **91**,
longitude **181**, SOG **102,3** nœuds, COG **360**, heading **511**.

## 3. Choix techniques : Google Colab + BigQuery, 100 % code

* **Aucun outil no-code** (pas de Talend, KNIME, Power BI ni Tableau) : extraction en Python
  (`websockets`, `requests`, `pandas`, `pyarrow`), traitement en **SQL BigQuery versionné**,
  visualisation en `matplotlib` / `plotly`, ML en `scikit-learn`.
* **Google Colab** : exécution des notebooks sans installation, authentification Google native
  (`google.colab.auth`), **Secrets Colab** pour la clé AISStream.
* **Google BigQuery** : entrepôt *serverless*, fonctions géographiques (`GEOGRAPHY`,
  `ST_GEOGPOINT`, `ST_DISTANCE`, `ST_DWITHIN`), partitionnement et clustering, gratuit dans
  les limites du free tier (1 To de requêtes et 10 Go de stockage par mois) ou en **Sandbox** sans carte bancaire.
* **Architecture lambda** : un *batch layer* (historique DMA, plusieurs millions de lignes) et un
  *speed layer* (flux AISStream en temps réel) convergent vers le même schéma harmonisé.
* **MongoDB Atlas / Neo4j Aura : non utilisés.** BigQuery stocke déjà les messages bruts aplatis
  (`ais_raw`) et calcule les relations port → port nécessaires ; ajouter une base NoSQL aurait
  multiplié les nœuds sans apport analytique. Le choix est volontaire, pour rester dans l'écosystème Google.

## 4. Architecture et workflow

```mermaid
flowchart LR
  subgraph SRC[Sources]
    A1[AISStream.io<br/>WebSocket temps réel]
    A2[DMA aisdk-AAAA-MM-JJ.zip<br/>ou NOAA MarineCadastre]
    A3[Open-Meteo<br/>Marine + Archive ERA5]
    A4[World Port Index<br/>+ ports.csv versionné]
  end
  subgraph COLAB[Google Colab · Python]
    N0[00 Connectivité<br/>+ détection mode BigQuery]
    N1b[01b Speed layer<br/>tampon 60 s → parquet]
    N1a[01a Batch layer<br/>morceaux, filtre zone,<br/>1 pos/min/navire]
    N3[03 Visualisation<br/>matplotlib · plotly]
    N4[04 Machine learning<br/>scikit-learn]
  end
  subgraph BQ[Google BigQuery · serverless]
    R[(ais_raw)]
    C[(ais_clean)]
    M[(ais_ml)]
  end
  A1 --> N1b -->|load job| R
  A2 --> N1a -->|load job| R
  A3 --> N1a
  A4 --> N1a
  R -->|SQL 00→09<br/>notebook 02| C --> M
  C -->|lit| N3
  M -->|lit| N4 -->|réécrit prédictions,<br/>clusters, anomalies| M
```

**Nœuds / composants** : 4 sources externes · 1 runtime Google Colab · 1 entrepôt BigQuery
*serverless* (aucun nœud à gérer) organisé en **3 datasets** · 0 base NoSQL (MongoDB Atlas Free
3 nœuds et Neo4j Aura Free 1 serveur non retenus, voir § 3).

| Étape | Notebook | Ce qui se passe |
|---|---|---|
| 0 · Vérification | `00_setup_connectivite` | Test réel de chaque source (HTTP 200 ou message WebSocket reçu en 30 s), détection Sandbox / facturation, bascule automatique en **fallback** |
| 1 · Extraction batch | `01a_extraction_batch` | DMA/NOAA 7 à 30 jours, lecture par morceaux dans le zip, filtre zone + types, 1 position/min/navire, parquet → `ais_raw.positions_hist` ; ports ; météo horaire ; **watermark** |
| 1 · Extraction speed | `01b_extraction_speed` | WebSocket AISStream, reconnexion avec backoff exponentiel, capture bornée, micro-batchs de 60 s → `ais_raw.positions_live` et `ais_raw.ship_static` |
| 2 · Traitement | `02_traitement_bigquery` | 10 scripts SQL numérotés (harmonisation, nettoyage, enrichissement, trajectoires, escales, KPI, features, contrôles qualité) |
| 3 · Visualisation | `03_visualisation` | 8 visuels PNG + 3 cartes HTML interactives dans `outputs/figures/` |
| 4 · Machine learning | `04_machine_learning` | Régression ETA (4 modèles), HDBSCAN des zones d'arrêt, K-Means des profils, Isolation Forest |

## 5. Sources de données et endpoints

| Source | Rôle | Endpoint | Accès |
|---|---|---|---|
| **AISStream.io** | Speed layer | `wss://stream.aisstream.io/v0/stream` — abonnement JSON `{"APIKey", "BoundingBoxes", "FilterMessageTypes"}` envoyé **dans les 3 s** ; messages `PositionReport`, `ShipStaticData` ([doc](https://aisstream.io/documentation)) | Clé gratuite (connexion GitHub) |
| **Danish Maritime Authority** | Batch layer (défaut) | `http://aisdata.ais.dk/{AAAA}/aisdk-{AAAA-MM-JJ}.zip` — ~550 Mo zippé, ~2,8 Go et ~15,5 M lignes par jour. Fichiers quotidiens publiés jusqu'au 26/02/2025 (vérifié) | Libre |
| **NOAA MarineCadastre** | Batch layer (alternative, zone Los Angeles / Long Beach) | `https://coast.noaa.gov/htdata/CMSP/AISDataHandler/{AAAA}/AIS_{AAAA_MM_JJ}.zip` | Libre |
| **Open-Meteo Marine** | Vagues, houle | `https://marine-api.open-meteo.com/v1/marine` (`wave_height`, `swell_wave_height`, `wave_period`) | Libre, sans clé |
| **Open-Meteo Archive (ERA5)** | Vent à 10 m | `https://archive-api.open-meteo.com/v1/archive` (`wind_speed_10m`, `wind_direction_10m`) | Libre, sans clé |
| **World Port Index (NGA, Pub. 150)** | Référentiel des ports | `https://msi.nga.mil/api/publications/download?type=view&key=16920959/SFH00000/UpdatedPub150.csv` | Libre ; repli sur `data/reference/ports.csv` |
| **Natural Earth 1:10m** | Trait de côte des cartes | `data/reference/coastline_ne10m.geojson` (découpé sur les zones) | Domaine public |

Le référentiel `data/reference/ports.csv` (34 ports, codes UN/LOCODE) a été **calibré sur les
données** : les zones d'arrêt non expliquées par la première version (rade de Skagen, Hirtshals,
Svendborg, Landskrona…) ont révélé des ports manquants, et le centre de Kiel a été recentré.

## 6. Les deux modes BigQuery (Sandbox / facturation)

Le notebook `00` détecte le mode automatiquement (`bigquery.mode: auto`) : il crée une table
sonde puis tente une instruction DML (`DELETE ... WHERE FALSE`). Refusée → **Sandbox**, acceptée → **facturation**.
Sans projet GCP ou sans réseau, tout bascule en **mode local** (fallback, entrepôt parquet), avec le même pipeline en pandas.

| | **Sandbox** (sans facturation) | **Facturation activée** (free tier) |
|---|---|---|
| Écriture | *load jobs* parquet uniquement (ni DML, ni streaming) | *load jobs* parquet |
| Mise à jour / dédoublonnage | `CREATE OR REPLACE TABLE t AS SELECT * FROM t WHERE TRUE QUALIFY ROW_NUMBER() OVER (PARTITION BY clé ORDER BY _ingested_at DESC) = 1` | chargement dans `_stg_<table>` puis **`MERGE`** sur la clé métier |
| Partitionnement des positions | par **`_ingest_date`**, clustering `mmsi, position_date` | par **`position_date`**, clustering `mmsi`, **filtre de partition obligatoire** |
| Expiration | tables et partitions expirent après **60 jours** | aucune |
| Sauvegarde | copie parquet des tables clés sur **Google Drive** (`bigquery.drive_backup_dir`) | inutile |

> **Pourquoi `_ingest_date` en Sandbox ?** En Sandbox, chaque partition expire 60 jours après la
> *date de la partition*. Les historiques DMA (2025) et NOAA sont plus anciens : partitionnées par
> `position_date`, leurs partitions seraient supprimées dès le chargement. Le partitionnement par date
> d'ingestion évite cette perte ; les requêtes filtrent toujours sur `position_date`.

**Contrôle des coûts** (les deux modes) : `maximum_bytes_billed` = 2 Go sur chaque requête,
filtres `position_date BETWEEN @start_date AND @end_date` dans tous les scripts, aucun `SELECT *`
sur les tables de positions (le client refuse une lecture sans liste de colonnes), volumétrie lue
dans les métadonnées des tables (0 octet facturé).

## 7. Volumes traités

Mesures réelles de l'exécution de référence (mode fallback, fichier DMA du 20/02/2025) :

| Étape | Lignes | Commentaire |
|---|---:|---|
| Fichier DMA brut `aisdk-2025-02-20.csv` | **15 514 267** | toutes zones, tous émetteurs |
| … dans la zone, classes A/B | 11 183 861 | filtrage spatial pendant la lecture par morceaux |
| … 1 position/min/navire, cargos + tankers + passagers | **512 504** | `ais_raw.positions_hist` (727 navires) — **réduction de 96,7 %** |
| Messages AISStream rejoués (dernière heure) | 58 522 + 501 statiques | `ais_raw.positions_live`, `ais_raw.ship_static` |
| Positions harmonisées et contrôlées | 571 026 | `ais_clean._positions_flagged` |
| **Positions propres** | **534 888** | `ais_clean.positions` (6,3 % sous-échantillonnées, 0,001 % de sauts aberrants) |
| Navires / états déclarés | 727 / 1 194 | `ais_clean.navires`, `ais_clean.navires_declarations` |
| Trajectoires (segments) | 1 404 | 119 796 km parcourus au total |
| Silences AIS > 2 h en mer | 86 | `ais_clean.silences_ais` |
| Arrêts ≥ 20 min / escales | 1 024 / 281 | `ais_clean.arrets`, `ais_clean.escales` |
| Météo horaire | 3 648 | 152 cellules de 0,5° × 24 h |
| Features ETA / navires / points d'arrêt | 4 769 / 732 / 186 050 | dataset `ais_ml` |

En production (7 à 30 jours), multiplier les volumes par le nombre de jours : ~3,6 M lignes
propres par semaine sur cette zone, soit quelques centaines de Mo dans BigQuery.

## 8. Dictionnaire de données

### `ais_raw` — données brutes (une table par source, colonnes techniques communes)

Colonnes techniques ajoutées à **chaque** chargement : `_source` (`dma`, `noaa`, `aisstream`, ou
`*_sample` en fallback), `_ingested_at` (horodatage UTC), `_ingest_date`, `_run_id`.

| Table | Clé | Colonnes principales |
|---|---|---|
| `positions_hist` | `mmsi`, `ts` | `ts` TIMESTAMP, `position_date` DATE, `lat`, `lon`, `sog`, `cog`, `heading`, `rot`, `nav_status_raw` (libellé DMA ou code), `ship_type_raw`, `name`, `imo`, `callsign`, `length`, `width`, `draught`, `destination`, `eta_raw`, `mobile_type` |
| `positions_live` | `mmsi`, `ts` | `ts`, `position_date`, `lat`, `lon`, `sog`, `cog`, `heading`, `rot`, `nav_status_raw` (code 0-15), `ship_name` |
| `ship_static` | `mmsi`, `ts` | `name`, `imo`, `callsign`, `ship_type_raw` (code 0-99), `dim_a…d`, `length`, `width`, `draught`, `destination`, `eta_raw` |
| `ports` | `port_id` | `port_name`, `country`, `lat`, `lon`, `harbor_size` (L/M/S/V), `radius_km`, `source` |
| `weather_hourly` | `time`, `cell_lat`, `cell_lon` | `wave_height_m`, `swell_height_m`, `wave_period_s`, `wind_speed_kn`, `wind_dir_deg` |
| `_load_log` | `run_id` | `source`, `target_table`, `rows_loaded`, `min_ts`, **`max_ts` (watermark)**, `warehouse_mode`, `status` |

### `ais_clean` — données nettoyées et enrichies

| Table | Grain | Colonnes principales |
|---|---|---|
| `ref_codes` | code AIS | `domain` (ship_type / nav_status / ship_category), `raw_value`, `code`, `category`, `label_fr` |
| `positions` | 1 position / min / navire | `ts`, `position_date`, `mmsi`, `lat`, `lon`, `sog`, `cog`, `heading`, `nav_status_code`, `nav_status_label`, `ship_category`, `length`, `draught`, `port_id` (le plus proche), `dist_port_km`, `in_port`, `wave_height_m`, `wind_speed_kn`, `segment_id`, `gap_prev_min`, `step_km` |
| `navires` | navire | dernière valeur connue : `name`, `imo`, `ship_category`, `ship_category_fr`, `length`, `width`, `draught`, `destination` |
| `navires_declarations` | changement d'état déclaré | `ts`, `mmsi`, `ship_category`, `draught`, `destination`, `eta_declared` |
| `trajectoires` | segment (silence > 30 min = nouveau segment) | `start_ts`, `end_ts`, `n_points`, `distance_km`, `avg_speed_kn`, `mean_sog_kn`, `start_port`, `end_port` |
| `silences_ais` | silence > 2 h en mer | `gap_start`, `gap_end`, `gap_h`, `gap_distance_km` |
| `arrets` | épisode SOG < 0,5 nd ≥ 20 min | `kind` (escale / mouillage / arret_en_mer), `port_id`, `start_ts`, `end_ts`, `duration_min`, `start_observed`, `end_observed` |
| `escales` | escale | `escale_id`, `port_id`, `arrival_ts`, `departure_ts`, `duration_h`, `anchorage_start_ts`, **`wait_h`**, `declared_eta`, **`eta_gap_h`**, `arrival_observed` |
| `kpi_port_jour`, `kpi_port_heure`, `kpi_vitesse_type`, `kpi_densite_grille`, `kpi_eta` | agrégats | escales, navires, durées, attentes, vitesses, densité, écart d'ETA |
| `_dq_results` | contrôle × exécution | `check_name`, `table_name`, `dimension`, `metric_value`, `threshold`, `status` (OK / FAIL / INFO) |

### `ais_ml` — features et résultats

| Table | Contenu |
|---|---|
| `features_eta` | points d'approche (≤ 100 km, ≤ 6 h avant l'arrivée, 1 point / 5 min / trajet) : `dist_port_km`, `sog`, `cap_ecart_deg`, `sog_moy_1h`, `length`, `draught`, `heure`, `jour_semaine`, `wave_height_m`, `wind_speed_kn`, `n_attente_port`, `eta_declaree_min`, cible **`minutes_restantes`** |
| `features_navires` | profil par navire : vitesses, `part_arret`, `escales_jour`, `n_ports`, `distance_km_jour`, `attente_moy_h`, `n_silences`, `n_arrets_mer`… |
| `features_arrets` | points immobiles (SOG < 0,5 nd) |
| `predictions_eta`, `clusters_zones`, `clusters_navires`, `anomalies` | sorties des modèles |

### Codes AIS décodés (extrait de `ref_codes`)

| Statut de navigation | Libellé | | Type de navire | Catégorie |
|---|---|---|---|---|
| 0 | En route au moteur | | 30 | Pêche |
| 1 | Au mouillage | | 31-32, 52 | Remorqueur |
| 2 | Non maître de sa manœuvre | | 36-37 | Plaisance / voile |
| 3 | Capacité de manœuvre restreinte | | 40-49 | Engin à grande vitesse |
| 5 | Amarré | | 50-59 | Service (pilote, SAR…) |
| 7 | En pêche | | **60-69** | **Passagers** |
| 8 | En route à la voile | | **70-79** | **Cargo** |
| 15 | Non défini | | **80-89** | **Tanker** |

La DMA fournit des libellés texte (« Cargo », « Under way using engine ») et AISStream / NOAA des
codes : les deux formes sont dans `ref_codes`, générée depuis `src/transform/ais_codes.py`.

## 9. Procédure d'exécution pas à pas

### 9.1 Clé AISStream

1. Aller sur <https://aisstream.io> → **Sign in with GitHub**.
2. Menu **API Keys** → **Create API Key** → copier la clé (elle ne doit jamais apparaître dans le code).

### 9.2 Projet Google Cloud et BigQuery

1. <https://console.cloud.google.com> → créer un projet (noter son **ID**).
2. Activer l'API BigQuery (activée par défaut sur un nouveau projet).
3. Au choix : rester en **Sandbox** (aucune carte bancaire) ou associer un compte de facturation
   (le projet reste gratuit dans le free tier ; le mode `billing` permet `MERGE` et le partitionnement par `position_date`).
4. Région conseillée : `EU` pour les détroits danois, `US` pour Los Angeles.

### 9.3 Secrets Colab

Dans Colab, icône **🔑 Secrets** (barre latérale) → ajouter et **autoriser l'accès au notebook** :

| Nom | Valeur |
|---|---|
| `AISSTREAM_API_KEY` | la clé AISStream |
| `GCP_PROJECT_ID` | l'ID du projet |
| `BQ_LOCATION` | `EU` (optionnel) |
| `BQ_MODE` | `auto` (optionnel : `sandbox`, `billing`, `local`) |

En local, copier `.env.example` en `.env` et le compléter (fichier ignoré par Git).

### 9.4 Ordre d'exécution

Ouvrir les notebooks dans Colab (*Fichier → Ouvrir un notebook → GitHub*, dépôt
`WilliamBellonSUPDEVINCI/BigData-TraficMaritime`) et les exécuter **dans cet ordre** (la première
cellule clone le dépôt défini par `REPO_URL`) :

| # | Notebook | Durée indicative (Colab) |
|---|---|---|
| 1 | `notebooks/00_setup_connectivite.ipynb` | < 1 min |
| 2 | `notebooks/01a_extraction_batch.ipynb` | ~5-8 min par jour DMA (téléchargement 550 Mo + filtrage) |
| 3 | `notebooks/01b_extraction_speed.ipynb` | durée de capture (`aisstream.capture_minutes`, 30 min par défaut) |
| 4 | `notebooks/02_traitement_bigquery.ipynb` | 1-3 min |
| 5 | `notebooks/03_visualisation.ipynb` | < 1 min |
| 6 | `notebooks/04_machine_learning.ipynb` | 1-3 min |

Chaque notebook commence par la même cellule : installation des paquets manquants, clonage du
dépôt, export des Secrets, authentification Google, détection de l'entrepôt.

### 9.5 Exécution locale / hors ligne

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows (source .venv/bin/activate sous Linux/macOS)
pip install -r requirements.txt
pytest                                                # 88 tests
AIS_FORCE_FALLBACK=1 python scripts/run_notebooks.py  # 6 notebooks sur l'échantillon, sans réseau
```

`AIS_FORCE_FALLBACK=1` force le mode fallback partout : échantillon `data/sample/` et entrepôt
parquet local `data/warehouse/` (mêmes tables que BigQuery). Paramétrage : tout est dans
`config/config.yaml` (zone, ports cibles, période, durée de capture, seuils…).

## 10. Visualisations

Générées automatiquement par le notebook `03` dans `outputs/figures/` (PNG + HTML interactif pour les cartes).
Couleurs fixes par type de navire (cargo bleu, tanker orange, passagers aqua), palette vérifiée pour le daltonisme.

| | |
|---|---|
| ![Densité](outputs/figures/01_densite_trafic.png) **Densité du trafic** — couloirs du Grand Belt, de l'Øresund, du Kattegat et route Kiel → Baltique ([HTML](outputs/figures/01_densite_trafic.html)) | ![Trajectoires](outputs/figures/02_trajectoires.png) **Trajectoires** de navires représentatifs colorées par vitesse ([HTML](outputs/figures/02_trajectoires.html)) |
| ![Live](outputs/figures/03_instantane_live.png) **Instantané live** du speed layer : 482 navires orientés selon leur cap ([HTML](outputs/figures/03_instantane_live.html)) | ![Activité](outputs/figures/04_activite_ports.png) **Activité horaire et hebdomadaire** des ports cibles |
| ![Vitesses](outputs/figures/05_vitesses_par_type.png) **Vitesses par type** : médiane 10,3 nd (cargo), 11,7 nd (passagers), 11,3 nd (tanker) | ![Attente](outputs/figures/06_attente_mouillage.png) **Attente au mouillage** avant l'entrée au port |
| ![ETA](outputs/figures/07_ecart_eta.png) **Écart ETA déclarée / arrivée réelle** | ![Synthèse](outputs/figures/08_synthese_ports.png) **Synthèse par port** (aussi en CSV : `outputs/tables/synthese_ports.csv`) |

Principaux constats sur la journée de référence : 281 escales dans 29 ports ; Göteborg et Rostock
concentrent le plus d'escales ; seules 15 escales sont précédées d'une attente au mouillage, la plus
fréquente devant Skagen (rade de soutage) et Göteborg ; l'écart médian entre ETA déclarée et arrivée
réelle est faible (+0,03 h), mais l'écart **absolu** moyen atteint 5,9 h, avec des ETA périmées de plus d'un jour (Kiel).

## 11. Résultats du machine learning

### 11.1 Régression : temps restant avant l'arrivée au port

* **Données** : 4 769 points d'approche, 98 trajets complets, 24 ports.
* **Découpage** : temporel et groupé par trajet — les 25 % de trajets arrivés en dernier forment le
  test (74 trajets / 3 607 points en entraînement, 24 trajets / 1 162 points en test). Aucun trajet
  n'est à la fois en entraînement et en test.
* **Variables** : distance au port, vitesse et écart entre route et direction du port, vitesse
  moyenne sur l'heure précédente, type, longueur, tirant d'eau, heure, jour, vagues, vent, nombre de
  navires déjà au mouillage devant le port, plus deux ETA « physiques » dérivées (distance / vitesse).

| Modèle | MAE (min) | RMSE (min) | R² | CV groupée MAE (min) |
|---|---:|---:|---:|---:|
| Baseline physique (distance / vitesse) | 65,9 | 98,7 | −0,12 | — |
| Ridge | 56,9 | 79,0 | 0,28 | 62,3 ± 13,2 |
| **Random Forest** (retenu) | **53,1** | 81,1 | 0,24 | **50,2 ± 6,7** |
| HistGradientBoosting | 57,5 | 84,0 | 0,19 | 53,3 ± 8,4 |
| *Sur les 799 points de test où le navire déclare une ETA :* | | | | |
| ETA déclarée par le navire | 298,1 | 832,2 | −77 | — |
| Random Forest | **41,7** | 61,5 | 0,57 | — |

**Lecture** : le modèle divise par plus de 7 l'erreur de l'ETA déclarée et réduit de 20 % celle de
la baseline physique. Les variables les plus utiles sont les ETA physiques, l'heure et la distance
(permutation importance). L'erreur reste élevée quand le navire est déjà tout près du port ou au mouillage :
la durée d'attente dépend de la disponibilité des quais, absente des données AIS. Sur une seule journée,
l'heure est en partie confondue avec la position dans la fenêtre de données ; un historique de 7 à 30 jours est nécessaire pour la généraliser.

| | | |
|---|---|---|
| ![Prédiction vs réel](outputs/figures/11_eta_pred_vs_reel.png) | ![Erreur selon la distance](outputs/figures/12_eta_erreur_distance.png) | ![Importance des variables](outputs/figures/13_eta_importance_variables.png) |

### 11.2 Clustering (a) : zones d'escale et de mouillage

HDBSCAN (distance haversine) sur les points immobiles, dédoublonnés à un point par navire et par
cellule de 100 m (une zone doit être fréquentée par plusieurs navires, et non par un seul navire amarré longtemps).

* **75 zones détectées** : 25 correspondent à un port du référentiel, 32 sont des **zones de mouillage**
  à moins de 25 km d'un port, 18 sont hors référentiel (rades, chantiers, zones d'attente en mer).
* **18 ports du référentiel sur 30** fréquentés ce jour-là sont retrouvés automatiquement. Les 12 ports
  manqués comptent peu de navires immobiles distincts sur la journée (2 à 13 positions dédoublonnées) :
  petits ports (Søby, Faaborg, Nyborg…) ou terminaux ferry à rotations rapides (Puttgarden, Ystad, Rønne) ;
  Kiel (22 positions) reste un cas à examiner. Avec 7 à 30 jours de données, la densité augmente.

![Zones d'arrêt](outputs/figures/10_zones_arret_clustering.png)

### 11.3 Clustering (b) : profils de comportement (K-Means)

k choisi par la silhouette (**k = 5**, silhouette 0,39), méthode du coude affichée pour contrôle, projection PCA 2D.

| Profil | Navires | Type dominant | Signature |
|---|---:|---|---|
| Navires en transit / long cours | 388 | cargo | 233 km/jour, aucune escale, 7 % du temps à l'arrêt |
| Navires stationnaires hors escale | 132 | passagers | 89 % du temps à l'arrêt, quasiment aucune escale détectée |
| Ferries / navettes régulières | 122 | passagers | 1,5 escale/jour, 11,4 nd de moyenne |
| Navires à quai (longues escales) | 66 | cargo | 96 % du temps à l'arrêt, escales de 22 h en moyenne |
| Navires en attente prolongée (mouillage) | 6 | tanker | 12,6 h d'attente moyenne avant l'escale |

| | |
|---|---|
| ![Choix de k](outputs/figures/14_kmeans_choix_k.png) | ![PCA](outputs/figures/15_kmeans_pca_profils.png) |

### 11.4 Bonus : comportements atypiques (Isolation Forest)

22 navires sur 714 sont signalés (3 %). Motifs les plus fréquents : silences AIS longs en mer,
vitesses erratiques, attentes très longues. Une anomalie statistique **n'est pas une infraction** : c'est
une liste de navires à examiner en priorité par un opérateur de sûreté maritime.

![Anomalies](outputs/figures/16_anomalies.png)

Graines aléatoires fixées (`project.random_seed = 42`) ; modèles sauvegardés avec `joblib` dans
`outputs/models/` (fichiers régénérables, non versionnés) ; tables de métriques dans `outputs/tables/`.

## 12. Qualité, tests et vérifications

**Contrôles qualité automatisés** (`ais_clean._dq_results`, à chaque exécution) :

| Contrôle | Résultat (référence) | Statut |
|---|---:|---|
| Doublons `mmsi` + `ts` dans `positions` | 0 | OK |
| Rejets MMSI invalides / positions invalides / doublons | 0 % / 0 % / 0 % | OK |
| Sous-échantillonnage (> 1 position / min) | 6,33 % | INFO |
| Sauts aberrants (> 50 nd) | 0,001 % | OK |
| Heures sans données (DMA / live) | 0 / 0 | OK |
| SOG / COG / heading manquants | 0,3 % / 5,3 % / 9,9 % | OK / OK / INFO |
| Volume par chargement | 512 504 (batch), 58 522 (live)… | OK |

Les rejets MMSI et position sont à 0 % sur l'échantillon parce que l'extraction batch a déjà
filtré la zone et les types de navires ; ces règles s'appliquent pleinement au flux temps réel.

**Tests `pytest`** (88 tests, `pytest` à la racine) : décodage AIS, valeurs « non disponibles »,
MMSI, doublons, sous-échantillonnage, sauts aberrants, segmentation des trajectoires, silences AIS,
détection d'escales et de mouillages, temps d'attente, écart d'ETA, distances et caps, aplatissement
des messages AISStream (dont l'ETA à cheval sur deux années), normalisation DMA, et **validation
syntaxique BigQuery de chaque script SQL** (`sqlglot`, dans les modes Sandbox et facturation, avec
vérification que chaque paramètre `@nom` est fourni par la configuration).

**Ce qui a été vérifié, et ce qui ne l'a pas été** :

* ✅ Les 6 notebooks s'exécutent de bout en bout en mode fallback, depuis un entrepôt vide
  (`AIS_FORCE_FALLBACK=1 python scripts/run_notebooks.py`, ~3 min 20 s). Les notebooks du dépôt contiennent ces sorties.
* ✅ Les endpoints DMA, NOAA, Open-Meteo et AISStream (documentation) répondent HTTP 200 ; l'échantillon a été construit à partir du vrai fichier DMA.
* ⚠️ Les scripts SQL sont validés syntaxiquement et miroirs des fonctions pandas testées, mais **n'ont pas été
  exécutés sur un projet BigQuery** lors du développement (pas de projet GCP disponible). Première exécution
  à surveiller dans le notebook `02`.
* ⚠️ La capture AISStream réelle n'a pas été lancée (pas de clé dans l'environnement de développement) ;
  le code a été testé sur le rejeu de l'échantillon au format AISStream.

## 13. Limites et pistes d'amélioration

* **Couverture AIS terrestre partielle** : au-delà de ~40 milles des côtes, les stations terrestres
  ne captent plus les navires ; certains « silences AIS » sont de simples trous de couverture
  (la côte polonaise, autour de Gdańsk, est peu couverte par la DMA).
* **Service AISStream gratuit sans garantie** de disponibilité ni de débit : d'où la reconnexion
  avec backoff, la capture bornée et le mode fallback.
* **Données déclaratives** : destination, ETA, type et tirant d'eau sont saisis à la main, parfois
  faux ou périmés (écart absolu moyen de 5,9 h, ETA de la veille pour plusieurs navires à Kiel).
* **Échantillon temporel limité** : une journée en fallback ; les attentes au mouillage, la
  saisonnalité hebdomadaire et le modèle ETA gagnent à disposer de 7 à 30 jours (paramètre `batch.n_days`).
* **Seuils métier** (20 min d'arrêt, rayons de port) : les ferries qui accostent moins de 20 min ne
  produisent pas d'escale ; les rayons du référentiel pourraient être appris à partir des zones HDBSCAN.
* **Filtre terre ferme** non activé (optionnel dans le cahier des charges) : le trait de côte Natural Earth est
  disponible dans `data/reference/` pour l'ajouter (`ST_CONTAINS` sur un polygone de terre).
* **Pour aller plus loin** : remplacer les micro-batchs Colab par **Pub/Sub + Dataflow** (vrai
  streaming continu vers BigQuery), orchestrer avec **Cloud Composer / Workflows**, entraîner le modèle ETA
  dans **BigQuery ML** ou **Vertex AI**, et ajouter les créneaux portuaires (données de quai) pour mieux prédire les attentes.

## 14. Arborescence du dépôt

```
.
├── README.md                     ← ce document
├── config/config.yaml            ← configuration centralisée (zone, période, seuils, ML…)
├── .env.example                  ← modèle des variables d'environnement (secrets hors dépôt)
├── requirements.txt              ← versions épinglées (local)
├── requirements-colab.txt        ← paquets absents de l'image Colab
├── notebooks/                    ← 00 → 04, exécutés (sorties visibles sur GitHub)
├── src/
│   ├── config.py                 ← lecture YAML + .env + Secrets Colab
│   ├── pipeline.py               ← orchestration de l'étape 2 (SQL BigQuery ou pandas)
│   ├── extract/                  ← AISStream (WebSocket), DMA/NOAA, Open-Meteo, ports, tâches
│   ├── transform/                ← codes AIS, nettoyage, enrichissement, trajectoires, escales, KPI, features, qualité
│   ├── ml/                       ← régression ETA, clustering, anomalies
│   ├── viz/                      ← style, cartes, graphiques, schéma du workflow
│   └── utils/                    ← client BigQuery bi-mode, géo, retries, logs, connectivité, journal des chargements
├── sql/                          ← 00_tables_brutes.sql → 09_controles_qualite.sql
├── tests/                        ← tests pytest
├── scripts/                      ← build_sample.py, make_notebooks.py, run_notebooks.py
├── data/
│   ├── sample/                   ← échantillon fallback (données réelles DMA + Open-Meteo)
│   └── reference/                ← ports.csv, trait de côte
└── outputs/
    ├── figures/                  ← PNG + HTML générés
    ├── tables/                   ← CSV (métriques, synthèse, volumes, profils)
    └── models/                   ← modèles joblib (non versionnés, régénérables)
```

Les notebooks sont générés par `scripts/make_notebooks.py` (source unique relue en revue de code) ;
toute la logique est dans `src/` et `sql/`.

## 15. Conditions d'utilisation des données

* **AIS DMA** : données publiées par la Danish Maritime Authority, réutilisation libre avec mention de la source
  ([conditions](https://www.dma.dk/safety-at-sea/navigational-information/ais-data)).
* **NOAA MarineCadastre** : données du gouvernement américain, domaine public
  ([conditions](https://hub.marinecadastre.gov/pages/vesseltraffic)).
* **AISStream.io** : service gratuit soumis à ses conditions d'utilisation ; usage non commercial,
  sans garantie de service ; ne pas redistribuer massivement les flux bruts.
* **Open-Meteo** : licence **CC BY 4.0**, attribution « Weather data by Open-Meteo.com » ; les données
  ERA5 sont issues de Copernicus (ECMWF).
* **World Port Index** : publication de la NGA (gouvernement américain), domaine public.
* **Natural Earth** : domaine public.

Les MMSI sont des identifiants de navires, pas des données personnelles ; l'analyse porte sur des
comportements de navires et n'a pas vocation à suivre des personnes.

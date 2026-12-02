"""Schéma du workflow (architecture lambda) généré par code → PNG."""
from __future__ import annotations

from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.viz.style import CATEGORICAL, GRID, SURFACE, TEXT, TEXT_2, apply_style, save

TEAL = CATEGORICAL[2]
BLUE = CATEGORICAL[0]
ORANGE = CATEGORICAL[1]


def _box(ax, x, y, w, h, title, sub="", edge=GRID, lw=1.2, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                facecolor=fill, edgecolor=edge, linewidth=lw))
    ax.text(x + w / 2, y + h * (0.62 if sub else 0.5), title, ha="center", va="center",
            fontsize=9.5, fontweight="semibold", color=TEXT)
    if sub:
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=7.8, color=TEXT_2)


def _arrow(ax, x0, y0, x1, y1, label="", color=TEXT_2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11,
                                 color=color, linewidth=1.2))
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.012, label, ha="center", fontsize=7.5, color=TEXT_2)


def draw_workflow(out_dir: Path) -> Path:
    """Dessine l'architecture : sources → Colab → BigQuery (3 datasets) → visualisation / ML."""
    apply_style()
    fig, ax = plt.subplots(figsize=(15, 8.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor(SURFACE)
    ax.add_patch(FancyBboxPatch((0.005, 0.01), 0.99, 0.94, boxstyle="round,pad=0,rounding_size=0.01",
                                facecolor="none", edgecolor=TEXT_2, linestyle=(0, (4, 3)), linewidth=1))
    ax.text(0.02, 0.965, "Dépôt GitHub — tout le projet est versionné (code, SQL, config, notebooks)",
            fontsize=10, color=TEXT_2)

    # Sources
    ax.text(0.03, 0.895, "Sources", fontsize=11, fontweight="semibold", color=TEXT)
    _box(ax, 0.02, 0.74, 0.17, 0.12, "AISStream.io", "WebSocket temps réel\nPositionReport, ShipStaticData", ORANGE)
    _box(ax, 0.02, 0.57, 0.17, 0.12, "DMA (ou NOAA)", "CSV AIS quotidiens\n~15 M lignes / jour", BLUE)
    _box(ax, 0.02, 0.40, 0.17, 0.12, "Open-Meteo", "Marine API (vagues)\nArchive API (vent)")
    _box(ax, 0.02, 0.23, 0.17, 0.12, "World Port Index", "NGA Pub. 150\n+ CSV ports versionné")

    # Colab
    ax.text(0.25, 0.895, "Google Colab (Python)", fontsize=11, fontweight="semibold", color=TEXT)
    _box(ax, 0.24, 0.74, 0.2, 0.12, "1b · Speed layer", "websockets, tampon 60 s\n→ parquet → load job", TEAL, 2)
    _box(ax, 0.24, 0.57, 0.2, 0.12, "1a · Batch layer", "lecture par morceaux, filtre zone,\n1 pos./min/navire → parquet", TEAL, 2)
    _box(ax, 0.24, 0.40, 0.2, 0.12, "1a · Enrichissements", "requests (retries, cache)", TEAL, 2)
    _box(ax, 0.24, 0.10, 0.2, 0.2, "0 · Connectivité", "tests HTTP 200 / message reçu\ndétection Sandbox / facturation\nfallback échantillon local", TEAL, 2)
    for y in (0.80, 0.63, 0.46):
        _arrow(ax, 0.19, y, 0.24, y)
    _arrow(ax, 0.19, 0.29, 0.24, 0.44)

    # BigQuery
    ax.text(0.51, 0.895, "Google BigQuery (serverless)", fontsize=11, fontweight="semibold", color=TEXT)
    _box(ax, 0.50, 0.70, 0.2, 0.16, "ais_raw", "positions_hist, positions_live\nship_static, ports, weather_hourly\n_load_log (watermark)", BLUE, 1.6)
    _box(ax, 0.50, 0.44, 0.2, 0.2, "ais_clean", "SQL 00→09 versionnés\npositions (partition + cluster mmsi)\ntrajectoires, escales, arrets\nkpi_*, _dq_results", BLUE, 1.6)
    _box(ax, 0.50, 0.24, 0.2, 0.14, "ais_ml", "features_eta / navires / arrets\npredictions_eta, clusters_*\nanomalies", BLUE, 1.6)
    _box(ax, 0.50, 0.08, 0.2, 0.1, "Mode Sandbox / facturation", "load jobs + QUALIFY ou MERGE")
    # toutes les extractions sont chargées dans ais_raw (load jobs parquet)
    for y0, y1 in ((0.80, 0.82), (0.63, 0.77), (0.46, 0.72)):
        _arrow(ax, 0.44, y0, 0.50, y1, "load job" if y0 == 0.80 else "")
    _arrow(ax, 0.60, 0.70, 0.60, 0.64, "")
    _arrow(ax, 0.60, 0.44, 0.60, 0.38, "")
    ax.text(0.612, 0.665, "2 · traitement SQL", fontsize=7.5, color=TEXT_2)

    # Consommation
    ax.text(0.77, 0.895, "Analyse (Python · Colab)", fontsize=11, fontweight="semibold", color=TEXT)
    _box(ax, 0.76, 0.62, 0.21, 0.2, "3 · Visualisation", "matplotlib (PNG), plotly (HTML)\ndensité, trajectoires, live,\nports, vitesses, attente, ETA", TEAL, 2)
    _box(ax, 0.76, 0.30, 0.21, 0.26, "4 · Machine learning", "Régression ETA : baseline,\nRidge, Random Forest, HistGB\nClustering : HDBSCAN (zones),\nK-Means (profils)\nBonus : Isolation Forest", TEAL, 2)
    _box(ax, 0.76, 0.10, 0.21, 0.14, "Option (non requise)", "MongoDB Atlas Free 3 nœuds\nNeo4j Aura Free 1 serveur")
    _arrow(ax, 0.70, 0.54, 0.76, 0.72, "lit")
    _arrow(ax, 0.70, 0.31, 0.76, 0.43, "lit")
    _arrow(ax, 0.76, 0.36, 0.70, 0.30, "réécrit")

    ax.text(0.02, 0.035, "Bordure teal = étape réalisée en Python dans Colab. Nœuds : 4 sources · 1 runtime Colab · "
            "1 entrepôt BigQuery serverless (3 datasets) · 0 base NoSQL obligatoire.",
            fontsize=8.5, color=TEXT_2)
    return save(fig, out_dir, "00_schema_workflow")

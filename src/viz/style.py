"""Charte graphique commune (palette validée daltonisme, typographie, export).

* Catégoriel (identité) : ordre fixe, jamais cyclé ; une catégorie garde sa
  couleur sur tous les graphiques (cargo = bleu, tanker = orange, passagers = aqua).
* Séquentiel (magnitude) : une seule teinte, du clair au foncé.
* Texte toujours dans les encres neutres, jamais dans la couleur d'une série.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # rendu sans écran (Colab, CI)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src.config import ROOT  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e4e3df"

CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CATEGORY_COLORS = {"cargo": CATEGORICAL[0], "tanker": CATEGORICAL[1], "passenger": CATEGORICAL[2]}
OTHER_COLOR = MUTED
CATEGORY_LABELS = {"cargo": "Cargo", "tanker": "Tanker", "passenger": "Passagers",
                   "fishing": "Pêche", "pleasure": "Plaisance", "unknown": "Inconnu"}

SEQ_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
            "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)


def category_color(cat: str) -> str:
    """Couleur fixe d'une catégorie de navire (gris pour « autres »)."""
    return CATEGORY_COLORS.get(cat, OTHER_COLOR)


def category_label(cat: str) -> str:
    """Libellé français d'une catégorie."""
    return CATEGORY_LABELS.get(cat, cat)


def apply_style() -> None:
    """Paramètres matplotlib : marques fines, grille discrète, axes sobres."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
        "axes.titlesize": 13, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 9, "font.size": 10,
        "lines.linewidth": 2, "figure.dpi": 110, "savefig.dpi": 150,
    })


def save(fig, out_dir: Path, name: str) -> Path:
    """Exporte une figure matplotlib en PNG dans ``outputs/figures``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_html(fig, out_dir: Path, name: str) -> Path:
    """Exporte une figure plotly en HTML autonome (plotly.js embarqué via CDN)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.html"
    fig.write_html(path, include_plotlyjs="cdn", full_html=True)
    return path


def load_coastline() -> list[list[list[float]]]:
    """Lignes de côte Natural Earth 1:10m découpées sur les zones d'étude."""
    path = ROOT / "data" / "reference" / "coastline_ne10m.geojson"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [line for f in data["features"] for line in f["geometry"]["coordinates"]]


def draw_coastline(ax, bbox: list) -> None:
    """Trace le trait de côte et fixe l'emprise [[lat0, lon0], [lat1, lon1]]."""
    for line in load_coastline():
        xs, ys = zip(*line)
        ax.plot(xs, ys, color=MUTED, linewidth=0.6, zorder=1)
    (la0, lo0), (la1, lo1) = bbox
    ax.set_xlim(min(lo0, lo1), max(lo0, lo1))
    ax.set_ylim(min(la0, la1), max(la0, la1))
    mid = (la0 + la1) / 2
    import math
    ax.set_aspect(1 / math.cos(math.radians(mid)))  # projection équirectangulaire locale
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(False)

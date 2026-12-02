"""Graphiques analytiques et ML (PNG) + tableau de synthèse par port."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from src.viz.style import (CATEGORICAL, GRID, MUTED, SEQ_CMAP, SURFACE, TEXT, TEXT_2, apply_style,
                           category_color, category_label, save)

DAYS_FR = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]


def _short(name: str) -> str:
    return str(name).split(" (")[0]


# --------------------------------------------------------------------------- #
# Activité portuaire
# --------------------------------------------------------------------------- #
def port_activity(hourly: pd.DataFrame, ports: pd.DataFrame, targets: list[str], out_dir: Path) -> Path:
    """Navires présents en moyenne par heure du jour et par jour de semaine (ports cibles)."""
    apply_style()
    h = hourly[hourly["port_id"].isin(targets)].merge(ports[["port_id", "port_name"]], on="port_id")
    h["port"] = h["port_name"].map(_short)
    # heures sans ligne = aucun navire présent → 0 (jours non couverts par les données → vide)
    by_hour = h.pivot_table(index="port", columns="heure", values="n_navires_presents", aggfunc="mean") \
        .reindex(columns=range(24)).fillna(0)
    by_dow = h.pivot_table(index="port", columns="jour_semaine", values="n_navires_presents", aggfunc="mean") \
        .reindex(columns=range(7))
    covered = by_dow.columns[by_dow.notna().any()]
    by_dow[covered] = by_dow[covered].fillna(0)
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.45 * max(len(by_hour), 4) + 2.2),
                             gridspec_kw={"width_ratios": [3.2, 1]})
    vmax = np.nanmax([by_hour.max().max(), by_dow.max().max(), 1])
    for ax, piv, labels, title in [(axes[0], by_hour, [f"{i}h" for i in range(24)], "Par heure du jour (UTC)"),
                                   (axes[1], by_dow, DAYS_FR, "Par jour de semaine")]:
        im = ax.imshow(piv.to_numpy(), aspect="auto", cmap=SEQ_CMAP, vmin=0, vmax=vmax)
        ax.set_xticks(range(len(labels)), labels, fontsize=8)
        ax.set_yticks(range(len(piv)), piv.index)
        ax.set_title(title, fontsize=11)
        ax.grid(False)
    axes[1].set_yticks([])
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01)
    cb.set_label("Navires présents dans le port (moyenne)", color=TEXT_2)
    fig.suptitle("Activité des ports cibles", x=0.01, ha="left", fontsize=13, fontweight="semibold", color=TEXT)
    return save(fig, out_dir, "04_activite_ports")


def speed_by_type(pos: pd.DataFrame, moving_thr: float, out_dir: Path) -> Path:
    """Distribution des vitesses des navires en mouvement, par type (boîtes + médiane)."""
    apply_style()
    m = pos[pos["sog"] >= moving_thr]
    cats = [c for c in ["cargo", "tanker", "passenger"] if c in m["ship_category"].unique()]
    cats += sorted(set(m["ship_category"]) - set(cats))
    data = [m.loc[m["ship_category"] == c, "sog"].to_numpy() for c in cats]
    fig, ax = plt.subplots(figsize=(9, 5))
    bp = ax.boxplot(data, vert=False, patch_artist=True, showfliers=False, widths=0.55,
                    medianprops=dict(color=TEXT, linewidth=1.5), whiskerprops=dict(color=TEXT_2),
                    capprops=dict(color=TEXT_2))
    for patch, c in zip(bp["boxes"], cats):
        patch.set_facecolor(category_color(c))
        patch.set_edgecolor(SURFACE)
        patch.set_alpha(0.9)
    ax.set_yticks(range(1, len(cats) + 1), [f"{category_label(c)}\n(n = {len(d):,})".replace(",", " ")
                                            for c, d in zip(cats, data)])
    for i, d in enumerate(data, start=1):
        ax.annotate(f"médiane {np.median(d):.1f} nd", (np.median(d), i + 0.33), fontsize=8,
                    color=TEXT_2, ha="center")
    ax.set_xlabel("Vitesse fond (nœuds)")
    ax.set_title(f"Vitesse des navires en mouvement (SOG ≥ {moving_thr} nd) par type")
    return save(fig, out_dir, "05_vitesses_par_type")


def waiting_by_port(escales: pd.DataFrame, out_dir: Path) -> Path:
    """Temps d'attente au mouillage avant l'escale, par port."""
    apply_style()
    w = escales.assign(port=escales["port_name"].map(_short))
    g = w.groupby("port").agg(n=("escale_id", "size"), n_att=("wait_h", lambda s: (s > 0).sum()),
                              att_moy=("wait_h", lambda s: s[s > 0].mean() if (s > 0).any() else 0.0))
    n_without = int(((g["n_att"] == 0) & (g["n"] >= 2)).sum())
    g = g[(g["n"] >= 2) & (g["n_att"] > 0)].sort_values("att_moy")
    fig, ax = plt.subplots(figsize=(9, 0.42 * max(len(g), 3) + 1.8))
    ax.barh(g.index, g["att_moy"], color=CATEGORICAL[0], height=0.6, edgecolor=SURFACE, linewidth=2)
    for y, (v, n_att, n) in enumerate(zip(g["att_moy"], g["n_att"], g["n"])):
        ax.annotate(f"{v:.1f} h  ({n_att}/{n} escales avec attente)", (v, y), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT_2)
    ax.set_xlabel("Attente moyenne au mouillage (h), escales avec attente\n"
                  f"{n_without} autres ports (≥ 2 escales) sans attente observée", color=TEXT_2)
    ax.set_title("Temps d'attente au mouillage avant l'entrée au port")
    ax.set_xlim(0, max(1.0, g["att_moy"].max() * 1.45))
    ax.grid(axis="y", visible=False)
    return save(fig, out_dir, "06_attente_mouillage")


def eta_gap(escales: pd.DataFrame, out_dir: Path) -> Path | None:
    """Écart entre arrivée réelle et ETA déclarée (positif = arrivée en retard)."""
    e = escales.dropna(subset=["eta_gap_h"])
    if e.empty:
        return None
    apply_style()
    fig, ax = plt.subplots(figsize=(9, 5))
    lim = float(np.clip(e["eta_gap_h"].abs().quantile(0.95), 2, 72))
    ax.hist(e["eta_gap_h"].clip(-lim, lim), bins=40, color=CATEGORICAL[0], edgecolor=SURFACE, linewidth=1)
    ax.axvline(0, color=TEXT, linewidth=1)
    med = e["eta_gap_h"].median()
    ax.annotate(f"médiane {med:+.1f} h\n|écart| moyen {e['eta_gap_h'].abs().mean():.1f} h\nn = {len(e)} escales",
                xy=(0.98, 0.95), xycoords="axes fraction", ha="right", va="top", fontsize=9, color=TEXT_2)
    ax.set_xlabel("Arrivée réelle − ETA déclarée (heures, bornée à ±%.0f h)" % lim)
    ax.set_ylabel("Escales")
    ax.set_title("Fiabilité de l'ETA déclarée par les navires")
    return save(fig, out_dir, "07_ecart_eta")


def port_summary_table(escales: pd.DataFrame, targets: list[str], out_tables: Path,
                       out_figs: Path) -> tuple[pd.DataFrame, Path, Path]:
    """Tableau de synthèse par port → CSV + image."""
    e = escales.copy()
    e["port"] = e["port_name"].map(_short)
    types = e.pivot_table(index="port", columns="ship_category", values="escale_id", aggfunc="size",
                          fill_value=0)
    types_txt = types.apply(lambda r: ", ".join(f"{category_label(c)} {int(v)}" for c, v in
                                                r.sort_values(ascending=False).items() if v > 0), axis=1)
    t = e.groupby("port").agg(cible=("port_id", lambda s: s.iloc[0] in targets),
                              escales=("escale_id", "size"), navires=("mmsi", "nunique"),
                              duree_moy_h=("duration_h", "mean"),
                              attente_moy_h=("wait_h", "mean"),
                              pct_avec_attente=("wait_h", lambda s: 100 * (s > 0).mean()))
    t["types_navires"] = types_txt
    t = t.sort_values("escales", ascending=False).round(1).reset_index()
    out_tables.mkdir(parents=True, exist_ok=True)
    csv = out_tables / "synthese_ports.csv"
    t.to_csv(csv, index=False, encoding="utf-8")

    apply_style()
    show = t.head(20)
    fig, ax = plt.subplots(figsize=(14, 0.3 * (len(show) + 1) + 0.6))
    ax.axis("off")
    headers = ["Port", "Cible", "Escales", "Navires", "Durée (h)", "Attente (h)",
               "% attente", "Escales par type de navire"]
    cells = [[r.port, "oui" if r.cible else "", r.escales, r.navires, f"{r.duree_moy_h:.1f}",
              f"{r.attente_moy_h:.1f}", f"{r.pct_avec_attente:.0f}", r.types_navires] for r in show.itertuples()]
    tb = ax.table(cellText=cells, colLabels=headers, bbox=[0, 0, 1, 1], cellLoc="left", colLoc="left",
                  colWidths=[0.14, 0.06, 0.07, 0.07, 0.08, 0.09, 0.08, 0.41])
    tb.auto_set_font_size(False)
    tb.set_fontsize(8.5)
    for (r, _c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_text_props(color=TEXT if r else TEXT_2, fontweight="semibold" if r == 0 else "normal")
        cell.set_facecolor("#f1f0ec" if r == 0 else SURFACE)
    ax.set_title("Synthèse des escales par port", loc="left")
    return t, csv, save(fig, out_figs, "08_synthese_ports")


# --------------------------------------------------------------------------- #
# Machine learning
# --------------------------------------------------------------------------- #
def pred_vs_actual(pred: pd.DataFrame, model: str, out_dir: Path) -> Path:
    """Prédiction vs réel (minutes restantes) pour le modèle retenu."""
    apply_style()
    y, p = pred["minutes_restantes"], pred[f"pred_{model}"]
    fig, ax = plt.subplots(figsize=(6.5, 6.2))
    ax.scatter(y, p, s=9, color=CATEGORICAL[0], alpha=0.35, edgecolor="none")
    m = float(max(y.max(), p.max()))
    ax.plot([0, m], [0, m], color=TEXT_2, linewidth=1, linestyle="--")
    ax.annotate("prédiction parfaite", (m * 0.62, m * 0.66), rotation=45, fontsize=8, color=TEXT_2)
    ax.set_xlabel("Temps restant réel (min)")
    ax.set_ylabel("Temps restant prédit (min)")
    ax.set_title(f"Prédiction vs réel — {model}")
    return save(fig, out_dir, "11_eta_pred_vs_reel")


def error_by_distance_chart(table: pd.DataFrame, out_dir: Path, models: dict[str, pd.DataFrame]) -> Path:
    """MAE par tranche de distance au port (barres groupées, ≤ 4 modèles)."""
    apply_style()
    fig, ax = plt.subplots(figsize=(10, 5))
    names = list(models)[:4]
    width = 0.8 / len(names)
    x = np.arange(len(table))
    for i, name in enumerate(names):
        ax.bar(x + i * width - 0.4 + width / 2, models[name]["MAE_min"], width=width * 0.92,
               color=CATEGORICAL[i], label=name, edgecolor=SURFACE, linewidth=1)
    ax.set_xticks(x, [f"{max(0, round(iv.left)):g}–{iv.right:g} km" for iv in table["tranche"]])
    ax.set_ylabel("MAE (minutes)")
    ax.set_xlabel("Distance au port")
    ax.legend(ncols=len(names), loc="upper left")
    ax.set_title("Erreur de prédiction selon la distance au port")
    ax.grid(axis="x", visible=False)
    return save(fig, out_dir, "12_eta_erreur_distance")


def importance_chart(imp: pd.DataFrame, model: str, out_dir: Path) -> Path:
    """Importance des variables par permutation (hausse de MAE en minutes)."""
    apply_style()
    d = imp.sort_values("hausse_MAE_min").tail(13)
    fig, ax = plt.subplots(figsize=(8.5, 0.38 * len(d) + 1.5))
    ax.barh(d["variable"], d["hausse_MAE_min"], xerr=d["std"], color=CATEGORICAL[0], height=0.6,
            error_kw=dict(ecolor=TEXT_2, lw=1), edgecolor=SURFACE)
    ax.set_xlabel("Hausse de la MAE quand la variable est permutée (minutes)")
    ax.set_title(f"Importance des variables (permutation) — {model}")
    ax.grid(axis="y", visible=False)
    return save(fig, out_dir, "13_eta_importance_variables")


def k_selection_chart(scores: pd.DataFrame, k: int, out_dir: Path) -> Path:
    """Méthode du coude et silhouette : deux panneaux (jamais deux axes Y)."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, title in [(axes[0], "inertie", "Méthode du coude (inertie)"),
                           (axes[1], "silhouette", "Score de silhouette")]:
        ax.plot(scores["k"], scores[col], color=CATEGORICAL[0], marker="o", markersize=7)
        sel = scores[scores["k"] == k]
        ax.scatter(sel["k"], sel[col], s=110, facecolor="none", edgecolor=TEXT, linewidth=1.5, zorder=5)
        ax.annotate(f"k = {k} retenu", (k, sel[col].iat[0]), xytext=(8, 8), textcoords="offset points",
                    fontsize=9, color=TEXT)
        ax.set_xlabel("Nombre de clusters k")
        ax.set_title(title, fontsize=11)
    return save(fig, out_dir, "14_kmeans_choix_k")


def pca_clusters_chart(assign: pd.DataFrame, variance: np.ndarray, out_dir: Path) -> Path:
    """Projection PCA 2D des navires colorée par profil (couleurs en ordre fixe)."""
    apply_style()
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    for i, (cl, s) in enumerate(assign.groupby("cluster")):
        color = CATEGORICAL[i] if i < len(CATEGORICAL) else MUTED
        ax.scatter(s["pc1"], s["pc2"], s=22, color=color, edgecolor=SURFACE, linewidth=0.8,
                   label=f"{s['profil'].iat[0]} ({len(s)})", alpha=0.9)
    ax.set_xlabel(f"PC1 ({variance[0] * 100:.0f} % de variance)")
    ax.set_ylabel(f"PC2 ({variance[1] * 100:.0f} % de variance)")
    ax.legend(loc="best", fontsize=8)
    ax.set_title("Profils de comportement des navires (K-Means, projection PCA)")
    return save(fig, out_dir, "15_kmeans_pca_profils")


def anomalies_chart(anom: pd.DataFrame, out_dir: Path, top: int = 12) -> Path:
    """Navires les plus atypiques (score Isolation Forest) avec motifs."""
    apply_style()
    d = anom.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(d) + 1.5))
    colors = [CATEGORICAL[1] if a else MUTED for a in d["is_anomalie"]]
    ax.barh(d["mmsi"].astype(str), d["score_anomalie"], color=colors, height=0.6, edgecolor=SURFACE)
    for y, (v, m) in enumerate(zip(d["score_anomalie"], d["motifs"])):
        ax.annotate(m, (v, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT_2)
    lo, hi = d["score_anomalie"].min(), d["score_anomalie"].max()
    ax.set_xlim(lo - 0.15 * (hi - lo) - 0.01, hi + 1.1 * (hi - lo) + 0.02)   # place pour les motifs
    ax.set_xlabel("Score d'anomalie (plus haut = plus atypique) — orange : signalé")
    ax.set_ylabel("MMSI")
    ax.set_title("Comportements atypiques (Isolation Forest)")
    ax.grid(axis="y", visible=False)
    return save(fig, out_dir, "16_anomalies")

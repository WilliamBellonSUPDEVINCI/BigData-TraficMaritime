"""Cartes : densité du trafic, trajectoires, instantané « live », zones d'arrêt.

Chaque carte est produite en PNG (matplotlib, trait de côte Natural Earth) et,
pour les cartes interactives, en HTML (plotly ``Scattergeo``, sans tuiles
externes).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, Normalize

from src.viz.style import (CATEGORICAL, MUTED, SEQ_BLUE, SEQ_CMAP, TEXT, TEXT_2, apply_style,
                           category_color, category_label, draw_coastline, save, save_html)


def _ports_layer(ax, ports: pd.DataFrame, targets: list[str]) -> None:
    """Ports cibles : marqueur sobre + étiquette (texte en encre neutre)."""
    t = ports[ports["port_id"].isin(targets)]
    ax.scatter(t["lon"], t["lat"], s=36, marker="s", facecolor="white", edgecolor=TEXT,
               linewidth=1.2, zorder=5)
    x_max = ax.get_xlim()[1]
    for _, p in t.iterrows():
        # étiquette à gauche si un autre port cible est juste à l'est, ou près du bord droit
        east = t[(t["lon"] > p["lon"]) & (t["lon"] - p["lon"] < 0.3) & ((t["lat"] - p["lat"]).abs() < 0.15)]
        left = not east.empty or p["lon"] > x_max - 0.8
        ax.annotate(p["port_name"].split(" (")[0], (p["lon"], p["lat"]),
                    xytext=(-6, 4) if left else (6, 4), ha="right" if left else "left",
                    textcoords="offset points", fontsize=8, color=TEXT, zorder=6)


def _geo_layout(fig: go.Figure, bbox: list, title: str) -> go.Figure:
    (la0, lo0), (la1, lo1) = bbox
    fig.update_geos(lataxis_range=[min(la0, la1), max(la0, la1)],
                    lonaxis_range=[min(lo0, lo1), max(lo0, lo1)], resolution=50,
                    showland=True, landcolor="#f1f0ec", showocean=True, oceancolor="#fcfcfb",
                    coastlinecolor=MUTED, showcountries=True, countrycolor="#d9d8d3",
                    projection_type="mercator")
    fig.update_layout(title=title, height=650, margin=dict(l=10, r=10, t=50, b=10),
                      paper_bgcolor="#fcfcfb", font=dict(color=TEXT))
    return fig


# --------------------------------------------------------------------------- #
# Densité
# --------------------------------------------------------------------------- #
def density_map(grid: pd.DataFrame, ports: pd.DataFrame, targets: list[str], bbox: list,
                resolution: float, out_dir: Path) -> list[Path]:
    """Heatmap de densité : nombre de positions par cellule (échelle log)."""
    apply_style()
    fig, ax = plt.subplots(figsize=(11, 7.5))
    lats = np.sort(grid["cell_lat"].unique())
    lons = np.sort(grid["cell_lon"].unique())
    piv = grid.pivot_table(index="cell_lat", columns="cell_lon", values="n_points").reindex(
        index=np.arange(lats.min(), lats.max() + resolution / 2, resolution).round(6),
        columns=np.arange(lons.min(), lons.max() + resolution / 2, resolution).round(6))
    lon_edges = np.append(piv.columns - resolution / 2, piv.columns[-1] + resolution / 2)
    lat_edges = np.append(piv.index - resolution / 2, piv.index[-1] + resolution / 2)
    mesh = ax.pcolormesh(lon_edges, lat_edges, np.ma.masked_invalid(piv.to_numpy()),
                         cmap=SEQ_CMAP, norm=LogNorm(vmin=1, vmax=max(2, grid["n_points"].max())),
                         zorder=2)
    draw_coastline(ax, bbox)
    _ports_layer(ax, ports, targets)
    cb = fig.colorbar(mesh, ax=ax, shrink=0.75, pad=0.02)
    cb.set_label("Positions par cellule (échelle log)", color=TEXT_2)
    ax.set_title(f"Densité du trafic AIS — cellules de {resolution}°")
    paths = [save(fig, out_dir, "01_densite_trafic")]

    g = go.Figure()
    g.add_trace(go.Scattergeo(
        lon=grid["cell_lon"], lat=grid["cell_lat"], mode="markers",
        marker=dict(size=4, color=np.log10(grid["n_points"]), colorscale=[[i / 12, c] for i, c in enumerate(SEQ_BLUE)],
                    colorbar=dict(title="log10(positions)"), opacity=0.85),
        text=[f"{n} positions, {v} navires" for n, v in zip(grid["n_points"], grid["n_navires"])],
        hovertemplate="%{text}<br>%{lat:.3f}, %{lon:.3f}<extra></extra>", name="densité"))
    t = ports[ports["port_id"].isin(targets)]
    g.add_trace(go.Scattergeo(lon=t["lon"], lat=t["lat"], mode="markers+text", text=t["port_name"],
                              textposition="top right", marker=dict(symbol="square", size=8, color="white",
                                                                     line=dict(color=TEXT, width=1.5)),
                              name="ports cibles", hovertemplate="%{text}<extra></extra>"))
    paths.append(save_html(_geo_layout(g, bbox, "Densité du trafic AIS"), out_dir, "01_densite_trafic"))
    return paths


# --------------------------------------------------------------------------- #
# Trajectoires
# --------------------------------------------------------------------------- #
def pick_representative_vessels(traj: pd.DataFrame, n_per_cat: int = 2) -> list[int]:
    """Navires représentatifs : plus longues distances parcourues par catégorie."""
    d = traj.groupby(["ship_category", "mmsi"])["distance_km"].sum().reset_index()
    d = d.sort_values("distance_km", ascending=False).groupby("ship_category").head(n_per_cat)
    return d["mmsi"].astype(int).tolist()


def trajectories_map(pos: pd.DataFrame, vessels: pd.DataFrame, mmsis: list[int],
                     ports: pd.DataFrame, targets: list[str], bbox: list, out_dir: Path) -> list[Path]:
    """Trajectoires de quelques navires, colorées par vitesse (SOG)."""
    apply_style()
    sub = pos[pos["mmsi"].isin(mmsis)].sort_values(["mmsi", "ts"])
    names = vessels.set_index("mmsi")["name"].to_dict()
    fig, ax = plt.subplots(figsize=(11, 7.5))
    norm = Normalize(vmin=0, vmax=max(1.0, float(sub["sog"].quantile(0.98))))
    lc = None
    for (mmsi, seg), s in sub.groupby(["mmsi", "segment_id"]):
        if len(s) < 2:
            continue
        pts = s[["lon", "lat"]].to_numpy()
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap=SEQ_CMAP, norm=norm, linewidth=2, zorder=3)
        lc.set_array(s["sog"].fillna(0).to_numpy()[1:])
        ax.add_collection(lc)
    for mmsi, s in sub.groupby("mmsi"):
        last = s.iloc[-1]
        ax.annotate(str(names.get(mmsi) or mmsi), (last["lon"], last["lat"]), xytext=(4, -10),
                    textcoords="offset points", fontsize=8, color=TEXT_2, zorder=6)
    draw_coastline(ax, bbox)
    _ports_layer(ax, ports, targets)
    if lc is not None:
        cb = fig.colorbar(lc, ax=ax, shrink=0.75, pad=0.02)
        cb.set_label("Vitesse fond (nœuds)", color=TEXT_2)
    ax.set_title(f"Trajectoires de {len(mmsis)} navires représentatifs, colorées par vitesse")
    paths = [save(fig, out_dir, "02_trajectoires")]

    g = go.Figure()
    for mmsi, s in sub.groupby("mmsi"):
        g.add_trace(go.Scattergeo(
            lon=s["lon"], lat=s["lat"], mode="markers", name=str(names.get(mmsi) or mmsi),
            marker=dict(size=4, color=s["sog"], colorscale=[[i / 12, c] for i, c in enumerate(SEQ_BLUE)],
                        cmin=0, cmax=norm.vmax, colorbar=dict(title="SOG (nd)") if mmsi == mmsis[0] else None),
            text=s["ts"].dt.strftime("%d/%m %H:%M"),
            hovertemplate="%{text}<br>SOG %{marker.color:.1f} nd<extra>%{fullData.name}</extra>"))
    paths.append(save_html(_geo_layout(g, bbox, "Trajectoires (couleur = vitesse)"), out_dir, "02_trajectoires"))
    return paths


# --------------------------------------------------------------------------- #
# Instantané live
# --------------------------------------------------------------------------- #
def live_snapshot_map(live: pd.DataFrame, ports: pd.DataFrame, targets: list[str], bbox: list,
                      out_dir: Path, title_suffix: str = "") -> list[Path]:
    """Dernière position de chaque navire du speed layer, orientée selon son cap."""
    apply_style()
    last = live.sort_values("ts").groupby("mmsi").tail(1).copy()
    angle = last["heading"].fillna(last["cog"])
    last["angle"] = angle
    fig, ax = plt.subplots(figsize=(11, 7.5))
    draw_coastline(ax, bbox)
    for cat, s in last.groupby("ship_category"):
        moving = s["angle"].notna() & (s["sog"].fillna(0) >= 0.5)
        rad = np.radians(s.loc[moving, "angle"])
        ax.quiver(s.loc[moving, "lon"], s.loc[moving, "lat"], np.sin(rad), np.cos(rad),
                  color=category_color(cat), scale=45, width=0.0035, headwidth=4, zorder=4,
                  label=f"{category_label(cat)} ({len(s)})")
        ax.scatter(s.loc[~moving, "lon"], s.loc[~moving, "lat"], s=14, color=category_color(cat),
                   edgecolor="white", linewidth=0.6, zorder=4)
    _ports_layer(ax, ports, targets)
    ts = last["ts"].max()
    ax.set_title(f"Instantané live — {len(last)} navires, {ts:%d/%m/%Y %H:%M} UTC{title_suffix}")
    ax.legend(loc="upper right", title="Flèche = cap, point = à l'arrêt")
    paths = [save(fig, out_dir, "03_instantane_live")]

    g = go.Figure()
    for cat, s in last.groupby("ship_category"):
        g.add_trace(go.Scattergeo(
            lon=s["lon"], lat=s["lat"], mode="markers", name=category_label(cat),
            marker=dict(symbol="triangle-up", size=9, angle=s["angle"].fillna(0), color=category_color(cat),
                        line=dict(color="white", width=0.5)),
            text=s["name"].fillna(s["mmsi"].astype(str)) if "name" in s else s["mmsi"].astype(str),
            customdata=np.stack([s["sog"].fillna(-1), s["angle"].fillna(-1)], axis=1),
            hovertemplate="%{text}<br>SOG %{customdata[0]:.1f} nd, cap %{customdata[1]:.0f}°<extra></extra>"))
    paths.append(save_html(_geo_layout(g, bbox, "Instantané live (speed layer)"), out_dir, "03_instantane_live"))
    return paths


# --------------------------------------------------------------------------- #
# Zones d'arrêt détectées (clustering)
# --------------------------------------------------------------------------- #
def stop_zones_map(labeled: pd.DataFrame, zones: pd.DataFrame, ports: pd.DataFrame, bbox: list,
                   out_dir: Path) -> list[Path]:
    """Points immobiles colorés par type de zone détectée, comparés aux ports de référence."""
    apply_style()
    colors = {"port_reference": CATEGORICAL[0], "mouillage_proche_port": CATEGORICAL[1],
              "zone_hors_referentiel": CATEGORICAL[2]}
    labels = {"port_reference": "Zone = port du référentiel",
              "mouillage_proche_port": "Zone de mouillage (près d'un port)",
              "zone_hors_referentiel": "Zone hors référentiel"}
    lab = labeled.merge(zones[["zone_label", "type_zone"]], on="zone_label", how="left")
    fig, ax = plt.subplots(figsize=(11, 7.5))
    draw_coastline(ax, bbox)
    noise = lab[lab["zone_label"] < 0]
    ax.scatter(noise["lon"], noise["lat"], s=2, color=MUTED, alpha=0.3, zorder=2, label="Bruit")
    for t, s in lab[lab["zone_label"] >= 0].groupby("type_zone"):
        ax.scatter(s["lon"], s["lat"], s=10, color=colors[t], zorder=3, label=labels[t])
    ax.scatter(ports["lon"], ports["lat"], s=60, marker="s", facecolor="none", edgecolor=TEXT,
               linewidth=1.1, zorder=5, label="Port du référentiel")
    ax.legend(loc="upper right")
    ax.set_title(f"Zones d'arrêt détectées automatiquement ({len(zones)} zones)")
    return [save(fig, out_dir, "10_zones_arret_clustering")]

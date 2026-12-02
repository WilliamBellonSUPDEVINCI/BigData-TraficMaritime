"""Contrôles qualité automatisés → ``ais_clean._dq_results``.

Équivalent SQL : ``sql/09_controles_qualite.sql`` (même structure de sortie).
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from src.transform.cleaning import REJECT_RULES

DQ_COLUMNS = ["run_id", "check_name", "table_name", "dimension", "metric_value",
              "threshold", "status", "computed_at"]


def _row(check: str, table: str, dim: str, value: float, threshold: float | None,
         higher_is_bad: bool = True) -> dict:
    if threshold is None:
        status = "INFO"
    else:
        status = "FAIL" if (value > threshold if higher_is_bad else value < threshold) else "OK"
    return {"check_name": check, "table_name": table, "dimension": dim,
            "metric_value": float(value), "threshold": threshold, "status": status}


def run_quality_checks(flagged: pd.DataFrame, positions: pd.DataFrame,
                       load_log: pd.DataFrame | None, run_id: str) -> pd.DataFrame:
    """Unicité, rejets par règle, couverture temporelle, volumes et complétude."""
    rows: list[dict] = []
    # 1. Unicité mmsi + timestamp dans la table propre
    n_dup = int(positions.duplicated(["mmsi", "ts"]).sum())
    rows.append(_row("unicite_mmsi_ts", "ais_clean.positions", "global", n_dup, 0))
    # 2. Pourcentage de lignes rejetées par règle
    total = max(len(flagged), 1)
    counts = flagged["reject_reason"].value_counts()
    for rule in REJECT_RULES:                       # toutes les règles, même à 0 %
        n = int(counts.get(rule, 0))
        thr = None if rule == "resampled" else 5.0
        rows.append(_row(f"rejet_{rule}_pct", "ais_clean._positions_flagged", "global",
                         round(100 * n / total, 4), thr))
    # 3. Couverture temporelle : heures sans aucune donnée, par source
    for src, sub in positions.groupby("_source"):
        hours = sub["ts"].dt.floor("h")
        full = pd.date_range(hours.min(), hours.max(), freq="h")
        rows.append(_row("heures_sans_donnees", "ais_clean.positions", src,
                         len(full.difference(pd.DatetimeIndex(hours.unique()))), 0))
    # 4. Complétude des champs cinématiques (après mise à NULL des valeurs « non disponibles »)
    for col in ("sog", "cog", "heading"):
        rows.append(_row(f"null_{col}_pct", "ais_clean.positions", "global",
                         round(100 * positions[col].isna().mean(), 4), 50.0 if col != "heading" else None))
    # 5. Volumes par chargement (journal des loads, micro-batchs regroupés par exécution)
    if load_log is not None and not load_log.empty:
        vol = load_log.groupby(["run_id", "source", "target_table"], as_index=False)["rows_loaded"].sum()
        for _, r in vol.iterrows():
            rows.append(_row("volume_chargement", r["target_table"], f"{r['source']}|{r['run_id']}",
                             r["rows_loaded"], 1, higher_is_bad=False))
    out = pd.DataFrame(rows)
    out["run_id"] = run_id
    out["computed_at"] = pd.Timestamp(datetime.now(timezone.utc))
    return out[DQ_COLUMNS]

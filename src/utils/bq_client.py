"""Client d'entrepôt « bi-mode » BigQuery, avec repli local.

Trois modes d'exécution, sélectionnés automatiquement (``bigquery.mode: auto``) :

* ``billing`` : facturation activée (gratuit dans le free tier). Écritures par
  *load jobs* parquet ; les mises à jour passent par une table de staging puis
  un ``MERGE`` sur la clé métier.
* ``sandbox`` : BigQuery Sandbox (ni DML, ni streaming, expiration 60 jours).
  Écritures par *load jobs* uniquement ; dédoublonnage par
  ``CREATE OR REPLACE TABLE ... AS SELECT ... QUALIFY ROW_NUMBER() ... = 1``.
  Les tables de positions sont partitionnées par ``_ingest_date`` car, en
  Sandbox, une partition dont la date a plus de 60 jours expire immédiatement
  (les historiques DMA/NOAA sont plus anciens).
* ``local`` : fallback hors ligne, tables stockées en parquet dans
  ``data/warehouse/<dataset>/<table>.parquet``.

Toutes les requêtes BigQuery sont bornées par ``maximum_bytes_billed``.
"""
from __future__ import annotations

import datetime as dt
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from typing import Any, Iterable, Literal

import pandas as pd

from src.config import ROOT, get, in_colab

log = logging.getLogger(__name__)

Mode = Literal["local", "sandbox", "billing"]
Filter = tuple[str, str, Any]


@dataclass(frozen=True)
class TableSpec:
    """Propriétés physiques d'une table (partitionnement, clustering)."""

    partition_field: str | None = None
    cluster_fields: tuple[str, ...] = ()
    require_partition_filter: bool = False
    large: bool = False          # grosse table : SELECT * interdit
    keys: tuple[str, ...] = ()   # clé métier (dédoublonnage / MERGE)


# Registre des tables partitionnées / volumineuses.
TABLE_SPECS: dict[tuple[str, str], TableSpec] = {
    ("raw", "positions_hist"): TableSpec("position_date", ("mmsi",), True, True, ("mmsi", "ts")),
    ("raw", "positions_live"): TableSpec("position_date", ("mmsi",), True, True, ("mmsi", "ts")),
    ("raw", "ship_static"): TableSpec(None, ("mmsi",), False, False, ("mmsi", "ts")),
    ("clean", "positions"): TableSpec("position_date", ("mmsi",), True, True, ("mmsi", "ts")),
}


@dataclass
class Warehouse:
    """Façade unique d'accès aux données, quel que soit le mode."""

    cfg: dict
    mode: Mode = "local"
    project: str | None = None
    location: str = "EU"
    client: Any = None
    reason: str = ""
    datasets: dict[str, str] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    # Construction / détection du mode
    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(cls, cfg: dict, mode: str | None = None) -> "Warehouse":
        """Crée l'entrepôt et détecte le mode (auto → billing/sandbox/local)."""
        wanted = (mode or get(cfg, "bigquery.mode") or "auto").lower()
        wh = cls(cfg=cfg, datasets=dict(cfg["bigquery"]["datasets"]),
                 project=get(cfg, "gcp.project_id"),
                 location=get(cfg, "gcp.location") or "EU")
        if wanted == "local":
            wh.reason = "mode local demandé dans la configuration"
            return wh
        if os.environ.get("AIS_FORCE_FALLBACK", "0").lower() in ("1", "true", "yes"):
            wh.reason = "fallback forcé (AIS_FORCE_FALLBACK=1) → entrepôt local"
            return wh
        if not wh.project:
            wh.reason = "GCP_PROJECT_ID absent → fallback local"
            log.warning(wh.reason)
            return wh
        try:
            wh.client = _make_client(wh.project, wh.location)
            wh.client.query("SELECT 1", job_config=wh._job_config()).result(timeout=60)
        except Exception as exc:  # BigQuery injoignable / non authentifié
            wh.client = None
            wh.reason = f"BigQuery indisponible ({type(exc).__name__}: {exc}) → fallback local"
            log.warning(wh.reason)
            return wh
        wh.ensure_datasets()
        if wanted in ("sandbox", "billing"):
            wh.mode = wanted  # type: ignore[assignment]
            wh.reason = f"mode {wanted} imposé par la configuration"
        else:
            wh.mode = wh._probe_billing()
        log.info("Entrepôt : mode=%s (%s)", wh.mode, wh.reason)
        return wh

    def _probe_billing(self) -> Mode:
        """Teste une instruction DML : refusée en Sandbox, acceptée sinon."""
        probe = self.fq("raw", "_mode_probe")
        self.client.query(f"CREATE OR REPLACE TABLE `{probe}` AS SELECT 1 AS x",
                          job_config=self._job_config()).result()
        try:
            self.client.query(f"DELETE FROM `{probe}` WHERE FALSE",
                              job_config=self._job_config()).result()
            self.reason = "instruction DML acceptée → facturation activée"
            return "billing"
        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("billing", "sandbox", "free tier", "dml")):
                self.reason = "DML refusé (projet sans facturation) → BigQuery Sandbox"
                return "sandbox"
            raise

    @property
    def is_bigquery(self) -> bool:
        """Vrai si les traitements s'exécutent dans BigQuery."""
        return self.mode in ("sandbox", "billing")

    # ------------------------------------------------------------------ #
    # Nommage / spécifications
    # ------------------------------------------------------------------ #
    def dataset(self, ds_key: str) -> str:
        """Nom réel du dataset (raw/clean/ml → ais_raw/ais_clean/ais_ml)."""
        return self.datasets[ds_key]

    def fq(self, ds_key: str, table: str) -> str:
        """Identifiant complet ``projet.dataset.table``."""
        return f"{self.project}.{self.dataset(ds_key)}.{table}"

    def spec(self, ds_key: str, table: str) -> TableSpec:
        """Spécification physique effective de la table dans le mode courant."""
        base = TABLE_SPECS.get((ds_key, table), TableSpec())
        if self.mode == "sandbox" and base.partition_field == "position_date":
            # Partitions datées > 60 jours supprimées en Sandbox → date d'ingestion.
            return TableSpec("_ingest_date", ("mmsi", "position_date"), False,
                             base.large, base.keys)
        return base

    def partition_ddl(self, ds_key: str, table: str) -> str:
        """Clause DDL PARTITION BY / CLUSTER BY / OPTIONS pour une table."""
        s = self.spec(ds_key, table)
        parts = []
        if s.partition_field:
            parts.append(f"PARTITION BY {s.partition_field}")
        if s.cluster_fields:
            parts.append("CLUSTER BY " + ", ".join(s.cluster_fields))
        if s.require_partition_filter:
            parts.append("OPTIONS (require_partition_filter = TRUE)")
        return "\n".join(parts)

    def _local_path(self, ds_key: str, table: str) -> Path:
        base = ROOT / self.cfg["bigquery"]["local_warehouse_dir"] / self.dataset(ds_key)
        base.mkdir(parents=True, exist_ok=True)
        return base / f"{table}.parquet"

    def _job_config(self, params: list | None = None):
        from google.cloud import bigquery
        return bigquery.QueryJobConfig(
            maximum_bytes_billed=int(self.cfg["bigquery"]["maximum_bytes_billed"]),
            query_parameters=params or [],
        )

    # ------------------------------------------------------------------ #
    # Datasets
    # ------------------------------------------------------------------ #
    def ensure_datasets(self) -> None:
        """Crée les 3 datasets s'ils n'existent pas (localisation configurée)."""
        if not self.client:
            return
        from google.cloud import bigquery
        for ds_key in self.datasets:
            ds = bigquery.Dataset(f"{self.project}.{self.dataset(ds_key)}")
            ds.location = self.location
            self.client.create_dataset(ds, exists_ok=True)

    # ------------------------------------------------------------------ #
    # Lecture
    # ------------------------------------------------------------------ #
    def exists(self, ds_key: str, table: str) -> bool:
        """La table existe-t-elle ?"""
        if not self.is_bigquery:
            return self._local_path(ds_key, table).exists()
        from google.api_core.exceptions import NotFound
        try:
            self.client.get_table(self.fq(ds_key, table))
            return True
        except NotFound:
            return False

    def read(self, ds_key: str, table: str, columns: list[str] | None = None,
             filters: list[Filter] | None = None, limit: int | None = None) -> pd.DataFrame:
        """Lit une table (colonnes explicites obligatoires sur les grosses tables).

        ``filters`` : liste de triplets ``(colonne, opérateur, valeur)`` avec
        les opérateurs ``= != < <= > >= in``. Traduits en paramètres SQL en
        mode BigQuery, en filtres pyarrow en mode local.
        """
        spec = self.spec(ds_key, table)
        if spec.large and not columns:
            raise ValueError(f"{ds_key}.{table} est volumineuse : listez les colonnes (pas de SELECT *)")
        if not self.is_bigquery:
            path = self._local_path(ds_key, table)
            if not path.exists():
                raise FileNotFoundError(f"Table locale absente : {path}")
            filters = filters or []
            # comme en SQL, on peut filtrer sur une colonne non sélectionnée
            needed = None if columns is None else list(dict.fromkeys(columns + [f[0] for f in filters]))
            df = _apply_filters(pd.read_parquet(path, columns=needed), filters)
            if columns is not None:
                df = df[columns]
            return df.head(limit) if limit else df.reset_index(drop=True)
        cols = ", ".join(f"`{c}`" for c in columns) if columns else "*"
        where, params = _filters_to_sql(filters or [])
        sql = f"SELECT {cols} FROM `{self.fq(ds_key, table)}` {where}"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return self.query(sql, params=params)

    def query(self, sql: str, params: dict | list | None = None) -> pd.DataFrame:
        """Exécute une requête BigQuery (bornée en octets) et renvoie un DataFrame."""
        if not self.is_bigquery:
            raise RuntimeError("query() n'est disponible qu'en mode BigQuery")
        qparams = _to_query_params(params) if isinstance(params, dict) else (params or [])
        job = self.client.query(sql, job_config=self._job_config(qparams))
        df = job.result().to_dataframe()
        log.info("Requête : %s lignes, %.1f Mo traités", len(df), (job.total_bytes_processed or 0) / 1e6)
        return df

    def execute(self, sql: str, params: dict | None = None) -> int:
        """Exécute une instruction/script sans résultat ; renvoie les octets traités."""
        if not self.is_bigquery:
            raise RuntimeError("execute() n'est disponible qu'en mode BigQuery")
        job = self.client.query(sql, job_config=self._job_config(_to_query_params(params or {})))
        job.result()
        return int(job.total_bytes_processed or 0)

    def render_sql(self, sql_text: str) -> str:
        """Substitue les variables ``${...}`` d'un script SQL versionné."""
        mapping = {
            "project": self.project or "local",
            "raw": self.dataset("raw"),
            "clean": self.dataset("clean"),
            "ml": self.dataset("ml"),
            "positions_partition": self.partition_ddl("clean", "positions"),
            "raw_positions_partition": self.partition_ddl("raw", "positions_hist"),
        }
        return Template(sql_text).substitute(mapping)

    def run_sql_file(self, path: Path, params: dict | None = None) -> int:
        """Exécute un fichier de ``sql/`` (script multi-instructions autorisé)."""
        sql = self.render_sql(Path(path).read_text(encoding="utf-8"))
        log.info("Exécution SQL : %s", Path(path).name)
        return self.execute(sql, params)

    def count(self, ds_key: str, table: str) -> int:
        """Nombre de lignes (métadonnées BigQuery : aucun octet facturé)."""
        if not self.exists(ds_key, table):
            return 0
        if self.is_bigquery:
            return int(self.client.get_table(self.fq(ds_key, table)).num_rows or 0)
        import pyarrow.parquet as pq
        return int(pq.ParquetFile(self._local_path(ds_key, table)).metadata.num_rows)

    # ------------------------------------------------------------------ #
    # Écriture
    # ------------------------------------------------------------------ #
    def write(self, df: pd.DataFrame, ds_key: str, table: str,
              how: Literal["append", "replace", "upsert"] = "append",
              keys: Iterable[str] | None = None) -> int:
        """Écrit un DataFrame ; ``upsert`` = dédoublonnage sur la clé métier.

        * local   : parquet (concaténation + ``drop_duplicates``) ;
        * sandbox : load job append puis ``CREATE OR REPLACE ... QUALIFY`` ;
        * billing : load job vers ``_stg_<table>`` puis ``MERGE``.
        """
        if df.empty:
            log.info("%s.%s : rien à écrire", ds_key, table)
            return 0
        keys = tuple(keys or self.spec(ds_key, table).keys)
        if how == "upsert" and not keys:
            raise ValueError("upsert nécessite une clé métier")
        df = _prepare_for_parquet(df)
        if not self.is_bigquery:
            self._write_local(df, ds_key, table, how, keys)
        elif how == "upsert" and self.exists(ds_key, table):
            if self.mode == "billing":
                self._merge(df, ds_key, table, keys)
            else:
                self._load(df, ds_key, table, "WRITE_APPEND")
                self.dedupe(ds_key, table, keys)
        else:
            disp = "WRITE_TRUNCATE" if how == "replace" else "WRITE_APPEND"
            self._load(df, ds_key, table, disp)
        log.info("%s.%s : %s lignes écrites (%s, mode %s)", ds_key, table, len(df), how, self.mode)
        return len(df)

    def _write_local(self, df: pd.DataFrame, ds_key: str, table: str,
                     how: str, keys: tuple[str, ...]) -> None:
        path = self._local_path(ds_key, table)
        if how != "replace" and path.exists():
            old = pd.read_parquet(path)
            df = pd.concat([old, df], ignore_index=True)
            if how == "upsert":
                order = "_ingested_at" if "_ingested_at" in df.columns else None
                if order:
                    df = df.sort_values(order, kind="stable")
                df = df.drop_duplicates(list(keys), keep="last")
        df.to_parquet(path, index=False, coerce_timestamps="us", allow_truncated_timestamps=True)

    def _load(self, df: pd.DataFrame, ds_key: str, table: str, disposition: str,
              target: str | None = None) -> None:
        """Load job BigQuery depuis un fichier parquet temporaire (pas de streaming)."""
        from google.cloud import bigquery
        spec = self.spec(ds_key, table)
        cfg = bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.PARQUET,
            write_disposition=disposition,
            schema_update_options=(
                [bigquery.SchemaUpdateOption.ALLOW_FIELD_ADDITION]
                if disposition == "WRITE_APPEND" else None),
        )
        if spec.partition_field and target is None:
            cfg.time_partitioning = bigquery.TimePartitioning(
                type_=bigquery.TimePartitioningType.DAY, field=spec.partition_field,
                require_partition_filter=spec.require_partition_filter or None)
        if spec.cluster_fields and target is None:
            cfg.clustering_fields = list(spec.cluster_fields)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "load.parquet"
            df.to_parquet(file, index=False, coerce_timestamps="us", allow_truncated_timestamps=True)
            with open(file, "rb") as fh:
                job = self.client.load_table_from_file(
                    fh, target or self.fq(ds_key, table), job_config=cfg)
            job.result()

    def _merge(self, df: pd.DataFrame, ds_key: str, table: str, keys: tuple[str, ...]) -> None:
        """Staging puis MERGE sur la clé métier (mode facturation)."""
        stg = self.fq(ds_key, f"_stg_{table}")
        self._load(df, ds_key, table, "WRITE_TRUNCATE", target=stg)
        cols = list(df.columns)
        on = " AND ".join(f"T.`{k}` = S.`{k}`" for k in keys)
        spec = self.spec(ds_key, table)
        params: dict[str, Any] = {}
        if spec.require_partition_filter and spec.partition_field in df.columns:
            on += f" AND T.`{spec.partition_field}` BETWEEN @pmin AND @pmax"
            params = {"pmin": df[spec.partition_field].min(), "pmax": df[spec.partition_field].max()}
        order = "_ingested_at" if "_ingested_at" in cols else keys[0]
        updates = ", ".join(f"`{c}` = S.`{c}`" for c in cols if c not in keys)
        sql = f"""
        MERGE `{self.fq(ds_key, table)}` T
        USING (
          SELECT * FROM `{stg}`
          WHERE TRUE
          QUALIFY ROW_NUMBER() OVER (PARTITION BY {", ".join(f"`{k}`" for k in keys)}
                                     ORDER BY `{order}` DESC) = 1
        ) S
        ON {on}
        WHEN MATCHED THEN UPDATE SET {updates}
        WHEN NOT MATCHED THEN INSERT ROW
        """
        self.execute(sql, params)
        self.client.delete_table(stg, not_found_ok=True)

    def dedupe(self, ds_key: str, table: str, keys: Iterable[str]) -> None:
        """Dédoublonnage sans DML : ``CREATE OR REPLACE TABLE ... QUALIFY``."""
        keys = list(keys)
        fq = self.fq(ds_key, table)
        cols = [f.name for f in self.client.get_table(fq).schema]
        order = "_ingested_at" if "_ingested_at" in cols else keys[0]
        sql = f"""
        CREATE OR REPLACE TABLE `{fq}`
        {self.partition_ddl(ds_key, table)}
        AS
        SELECT * FROM `{fq}`
        WHERE TRUE
        QUALIFY ROW_NUMBER() OVER (PARTITION BY {", ".join(f"`{k}`" for k in keys)}
                                   ORDER BY `{order}` DESC) = 1
        """
        self.execute(sql)

    # ------------------------------------------------------------------ #
    # Sauvegarde Drive (Sandbox)
    # ------------------------------------------------------------------ #
    def backup_to_drive(self) -> list[Path]:
        """Copie parquet des tables clés sur Google Drive (mode Sandbox)."""
        target = Path(self.cfg["bigquery"]["drive_backup_dir"])
        if not in_colab() or not Path("/content/drive/MyDrive").exists():
            log.info("Drive non monté : sauvegarde parquet ignorée")
            return []
        target.mkdir(parents=True, exist_ok=True)
        written = []
        for ds_key, table in self.cfg["bigquery"]["tables_to_backup"]:
            if not self.exists(ds_key, table):
                continue
            if self.is_bigquery:
                cols = [f.name for f in self.client.get_table(self.fq(ds_key, table)).schema]
                df = self.read(ds_key, table, columns=cols)
            else:
                src = self._local_path(ds_key, table)
                shutil.copy(src, target / src.name)
                written.append(target / src.name)
                continue
            out = target / f"{self.dataset(ds_key)}__{table}.parquet"
            df.to_parquet(out, index=False)
            written.append(out)
        log.info("Sauvegarde Drive : %s fichiers", len(written))
        return written


# ---------------------------------------------------------------------- #
# Fonctions internes
# ---------------------------------------------------------------------- #
def authenticate() -> None:
    """Authentification GCP : Colab (compte Google) ou ADC / compte de service."""
    if in_colab():
        from google.colab import auth
        auth.authenticate_user()
    # Hors Colab : GOOGLE_APPLICATION_CREDENTIALS ou `gcloud auth application-default login`.


def _make_client(project: str, location: str):
    from google.cloud import bigquery
    return bigquery.Client(project=project, location=location)


def _prepare_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise les types pour un chargement parquet fidèle dans BigQuery."""
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if pd.api.types.is_datetime64_any_dtype(s) and getattr(s.dt, "tz", None) is None:
            out[col] = s.dt.tz_localize("UTC")
        elif s.dtype == "object" and len(s.dropna()) and isinstance(s.dropna().iloc[0], dt.date) \
                and not isinstance(s.dropna().iloc[0], dt.datetime):
            out[col] = pd.to_datetime(s).dt.date
    return out


_OPS = {"=", "!=", "<", "<=", ">", ">=", "in"}


def _apply_filters(df: pd.DataFrame, filters: list[Filter]) -> pd.DataFrame:
    for col, op, val in filters:
        if op not in _OPS:
            raise ValueError(f"Opérateur non supporté : {op}")
        s = df[col]
        if isinstance(val, dt.date) and not isinstance(val, dt.datetime) \
                and pd.api.types.is_datetime64_any_dtype(s):
            val = pd.Timestamp(val, tz=getattr(s.dt, "tz", None))
        elif isinstance(val, (dt.datetime, pd.Timestamp)) and pd.api.types.is_datetime64_any_dtype(s):
            val = pd.Timestamp(val)
            if s.dt.tz is not None and val.tzinfo is None:
                val = val.tz_localize("UTC")
        mask = {
            "=": lambda: s == val, "!=": lambda: s != val, "<": lambda: s < val,
            "<=": lambda: s <= val, ">": lambda: s > val, ">=": lambda: s >= val,
            "in": lambda: s.isin(list(val)),
        }[op]()
        df = df[mask]
    return df


def _filters_to_sql(filters: list[Filter]) -> tuple[str, dict]:
    clauses, params = [], {}
    for i, (col, op, val) in enumerate(filters):
        if op not in _OPS:
            raise ValueError(f"Opérateur non supporté : {op}")
        name = f"p{i}"
        clauses.append(f"`{col}` IN UNNEST(@{name})" if op == "in" else f"`{col}` {op} @{name}")
        params[name] = list(val) if op == "in" else val
    return ("WHERE " + " AND ".join(clauses)) if clauses else "", params


def _bq_type(value: Any) -> str:
    if isinstance(value, bool):
        return "BOOL"
    if isinstance(value, int):
        return "INT64"
    if isinstance(value, float):
        return "FLOAT64"
    if isinstance(value, (dt.datetime, pd.Timestamp)):
        return "TIMESTAMP"
    if isinstance(value, dt.date):
        return "DATE"
    return "STRING"


def _to_query_params(params: dict) -> list:
    """Convertit un dict Python en paramètres de requête BigQuery typés."""
    from google.cloud import bigquery
    out = []
    for name, value in params.items():
        if hasattr(value, "item"):  # scalaires numpy
            value = value.item()
        if isinstance(value, (list, tuple)):
            vals = [v.item() if hasattr(v, "item") else v for v in value]
            out.append(bigquery.ArrayQueryParameter(name, _bq_type(vals[0]) if vals else "STRING", vals))
        else:
            out.append(bigquery.ScalarQueryParameter(name, _bq_type(value), value))
    return out

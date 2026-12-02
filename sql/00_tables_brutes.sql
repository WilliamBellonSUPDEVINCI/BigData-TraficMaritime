-- =============================================================================
-- 00 — Tables brutes (création si absentes)
-- Garantit que les scripts suivants s'exécutent même si une source n'a pas été
-- chargée (ex. pas de capture temps réel). Les load jobs créent normalement ces
-- tables ; ce script n'a d'effet que lors d'une première exécution partielle.
-- Les variables (projet, datasets, partitionnement) sont substituées par
-- src/utils/bq_client.Warehouse.render_sql ; les seuils sont des paramètres @nom.
-- =============================================================================

CREATE TABLE IF NOT EXISTS `${project}.${raw}.positions_hist` (
  ts TIMESTAMP, position_date DATE, mmsi INT64,
  lat FLOAT64, lon FLOAT64, sog FLOAT64, cog FLOAT64, heading FLOAT64, rot FLOAT64,
  nav_status_raw STRING, ship_type_raw STRING, name STRING, imo STRING, callsign STRING,
  length FLOAT64, width FLOAT64, draught FLOAT64, destination STRING, eta_raw STRING,
  mobile_type STRING,
  _source STRING, _ingested_at TIMESTAMP, _ingest_date DATE, _run_id STRING
)
${raw_positions_partition};

CREATE TABLE IF NOT EXISTS `${project}.${raw}.positions_live` (
  ts TIMESTAMP, position_date DATE, mmsi INT64,
  lat FLOAT64, lon FLOAT64, sog FLOAT64, cog FLOAT64, heading FLOAT64, rot FLOAT64,
  nav_status_raw STRING, ship_name STRING,
  _source STRING, _ingested_at TIMESTAMP, _ingest_date DATE, _run_id STRING
)
${raw_positions_partition};

CREATE TABLE IF NOT EXISTS `${project}.${raw}.ship_static` (
  ts TIMESTAMP, mmsi INT64, name STRING, imo STRING, callsign STRING, ship_type_raw STRING,
  dim_a FLOAT64, dim_b FLOAT64, dim_c FLOAT64, dim_d FLOAT64,
  length FLOAT64, width FLOAT64, draught FLOAT64, destination STRING, eta_raw STRING,
  _source STRING, _ingested_at TIMESTAMP, _ingest_date DATE, _run_id STRING
)
CLUSTER BY mmsi;

CREATE TABLE IF NOT EXISTS `${project}.${raw}.weather_hourly` (
  time TIMESTAMP, cell_lat FLOAT64, cell_lon FLOAT64,
  wave_height_m FLOAT64, swell_height_m FLOAT64, wave_period_s FLOAT64,
  wind_speed_kn FLOAT64, wind_dir_deg FLOAT64, weather_date DATE,
  _source STRING, _ingested_at TIMESTAMP, _ingest_date DATE, _run_id STRING
);

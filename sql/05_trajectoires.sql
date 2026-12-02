-- =============================================================================
-- 05 — Trajectoires (segments) et silences AIS (« dark periods »)
--   → ais_clean.trajectoires : distance (somme des ST_DISTANCE), durée, vitesses
--   → ais_clean.silences_ais : écart > @dark_period_min_h heures, hors port
-- Équivalent pandas : src/transform/trajectories.py.
-- =============================================================================

CREATE OR REPLACE TABLE `${project}.${clean}.trajectoires` AS
WITH seg AS (
  SELECT
    segment_id,
    ANY_VALUE(mmsi) AS mmsi,
    ANY_VALUE(ship_category) AS ship_category,
    MIN(ts) AS start_ts,
    MAX(ts) AS end_ts,
    COUNT(*) AS n_points,
    ROUND(SUM(step_km), 3) AS distance_km,
    AVG(sog) AS mean_sog_kn,
    MAX(sog) AS max_sog_kn,
    ARRAY_AGG(STRUCT(lat, lon, port_id, in_port) ORDER BY ts LIMIT 1)[OFFSET(0)] AS first_pt,
    ARRAY_AGG(STRUCT(lat, lon, port_id, in_port) ORDER BY ts DESC LIMIT 1)[OFFSET(0)] AS last_pt
  FROM `${project}.${clean}.positions`
  WHERE position_date BETWEEN @start_date AND @end_date
  GROUP BY segment_id
)
SELECT
  segment_id, mmsi, ship_category, start_ts, end_ts, n_points, distance_km,
  mean_sog_kn, max_sog_kn,
  first_pt.lat AS start_lat, first_pt.lon AS start_lon,
  last_pt.lat AS end_lat, last_pt.lon AS end_lon,
  IF(first_pt.in_port, first_pt.port_id, NULL) AS start_port,
  IF(last_pt.in_port, last_pt.port_id, NULL) AS end_port,
  TIMESTAMP_DIFF(end_ts, start_ts, SECOND) / 3600 AS duration_h,
  SAFE_DIVIDE(distance_km / 1.852, TIMESTAMP_DIFF(end_ts, start_ts, SECOND) / 3600) AS avg_speed_kn
FROM seg;


CREATE OR REPLACE TABLE `${project}.${clean}.silences_ais` AS
WITH w AS (
  SELECT
    mmsi, ship_category, ts, lat, lon, in_port,
    LAG(ts) OVER win AS prev_ts,
    LAG(lat) OVER win AS prev_lat,
    LAG(lon) OVER win AS prev_lon,
    LAG(in_port) OVER win AS prev_in_port
  FROM `${project}.${clean}.positions`
  WHERE position_date BETWEEN @start_date AND @end_date
  WINDOW win AS (PARTITION BY mmsi ORDER BY ts)
)
SELECT
  mmsi, ship_category,
  prev_ts AS gap_start, ts AS gap_end,
  prev_lat AS start_lat, prev_lon AS start_lon, lat AS end_lat, lon AS end_lon,
  ROUND(TIMESTAMP_DIFF(ts, prev_ts, SECOND) / 3600, 3) AS gap_h,
  ROUND(ST_DISTANCE(ST_GEOGPOINT(prev_lon, prev_lat), ST_GEOGPOINT(lon, lat)) / 1000, 3) AS gap_distance_km
FROM w
WHERE TIMESTAMP_DIFF(ts, prev_ts, SECOND) / 3600 > @dark_period_min_h
  AND prev_in_port = FALSE
  AND in_port = FALSE;

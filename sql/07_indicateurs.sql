-- =============================================================================
-- 07 — Indicateurs de trafic
--   kpi_port_jour      : escales, navires, durée et attente moyennes par port et par jour
--   kpi_port_heure     : navires présents et arrivées par port et par heure
--   kpi_vitesse_type   : vitesse des navires en mouvement par type
--   kpi_densite_grille : densité de trafic par cellule de @grid_res degrés
--   kpi_eta            : écart ETA déclarée / arrivée réelle par port
-- Équivalent pandas : src/transform/indicators.py.
-- =============================================================================

CREATE OR REPLACE TABLE `${project}.${clean}.kpi_port_jour` AS
SELECT
  port_id, port_name, DATE(arrival_ts) AS day,
  COUNT(*) AS n_escales,
  COUNT(DISTINCT mmsi) AS n_navires,
  ROUND(AVG(duration_h), 3) AS duree_moy_h,
  ROUND(AVG(wait_h), 3) AS attente_moy_h
FROM `${project}.${clean}.escales`
GROUP BY port_id, port_name, day;


CREATE OR REPLACE TABLE `${project}.${clean}.kpi_port_heure` AS
WITH present AS (
  SELECT port_id, TIMESTAMP_TRUNC(ts, HOUR) AS hour, COUNT(DISTINCT mmsi) AS n
  FROM `${project}.${clean}.positions`
  WHERE position_date BETWEEN @start_date AND @end_date AND in_port
  GROUP BY port_id, hour
),
arrivals AS (
  SELECT port_id, TIMESTAMP_TRUNC(arrival_ts, HOUR) AS hour, COUNT(*) AS n
  FROM `${project}.${clean}.escales`
  GROUP BY port_id, hour
)
SELECT
  COALESCE(p.port_id, a.port_id) AS port_id,
  COALESCE(p.hour, a.hour) AS hour,
  COALESCE(p.n, 0) AS n_navires_presents,
  COALESCE(a.n, 0) AS n_arrivees,
  EXTRACT(HOUR FROM COALESCE(p.hour, a.hour)) AS heure,
  MOD(EXTRACT(DAYOFWEEK FROM COALESCE(p.hour, a.hour)) + 5, 7) AS jour_semaine  -- 0 = lundi
FROM present AS p
FULL OUTER JOIN arrivals AS a
  ON p.port_id = a.port_id AND p.hour = a.hour;


CREATE OR REPLACE TABLE `${project}.${clean}.kpi_vitesse_type` AS
SELECT
  ship_category,
  COUNT(*) AS n_points,
  ROUND(AVG(sog), 3) AS vitesse_moy_kn,
  ROUND(APPROX_QUANTILES(sog, 100)[OFFSET(50)], 3) AS vitesse_mediane_kn,
  ROUND(APPROX_QUANTILES(sog, 100)[OFFSET(90)], 3) AS vitesse_p90_kn
FROM `${project}.${clean}.positions`
WHERE position_date BETWEEN @start_date AND @end_date
  AND sog >= @stop_speed_kn
GROUP BY ship_category;


CREATE OR REPLACE TABLE `${project}.${clean}.kpi_densite_grille` AS
SELECT
  ROUND(FLOOR(lat / @grid_res) * @grid_res + @grid_res / 2, 6) AS cell_lat,
  ROUND(FLOOR(lon / @grid_res) * @grid_res + @grid_res / 2, 6) AS cell_lon,
  COUNT(*) AS n_points,
  COUNT(DISTINCT mmsi) AS n_navires
FROM `${project}.${clean}.positions`
WHERE position_date BETWEEN @start_date AND @end_date
GROUP BY cell_lat, cell_lon;


CREATE OR REPLACE TABLE `${project}.${clean}.kpi_eta` AS
SELECT
  port_id, port_name,
  COUNT(*) AS n_escales,
  ROUND(AVG(eta_gap_h), 3) AS ecart_moy_h,
  ROUND(AVG(ABS(eta_gap_h)), 3) AS ecart_abs_moy_h,
  ROUND(APPROX_QUANTILES(eta_gap_h, 100)[OFFSET(50)], 3) AS ecart_median_h
FROM `${project}.${clean}.escales`
WHERE eta_gap_h IS NOT NULL
GROUP BY port_id, port_name;

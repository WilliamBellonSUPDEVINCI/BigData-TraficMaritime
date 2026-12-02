-- =============================================================================
-- 06 — Arrêts, escales et mouillages
--   → ais_clean.arrets  : épisodes SOG < @stop_speed_kn d'au moins @stop_min_duration_min
--                         classés escale (dans le rayon du port) / mouillage
--                         (< @anchorage_radius_km) / arret_en_mer
--   → ais_clean.escales : arrêts à quai fusionnés, temps d'attente au mouillage,
--                         écart ETA déclarée / arrivée réelle
-- Équivalent pandas : src/transform/port_calls.py.
-- =============================================================================

CREATE OR REPLACE TABLE `${project}.${clean}.arrets` AS
WITH p AS (
  SELECT
    mmsi, ts, lat, lon, ship_category,
    COALESCE(sog < @stop_speed_kn, FALSE) AS stat,
    LAG(COALESCE(sog < @stop_speed_kn, FALSE)) OVER w AS prev_stat,
    TIMESTAMP_DIFF(ts, LAG(ts) OVER w, SECOND) / 60 AS gap_prev,
    TIMESTAMP_DIFF(LEAD(ts) OVER w, ts, SECOND) / 60 AS gap_next
  FROM `${project}.${clean}.positions`
  WHERE position_date BETWEEN @start_date AND @end_date
  WINDOW w AS (PARTITION BY mmsi ORDER BY ts)
),
flags AS (
  SELECT
    *,
    IF(prev_stat IS NULL OR stat != prev_stat OR gap_prev IS NULL
       OR gap_prev > @stop_max_gap_min, 1, 0) AS new_ep,
    (gap_prev IS NOT NULL AND gap_prev <= @stop_max_gap_min) AS seen_before,
    (gap_next IS NOT NULL AND gap_next <= @stop_max_gap_min) AS seen_after
  FROM p
),
episodes AS (
  SELECT *, SUM(new_ep) OVER (PARTITION BY mmsi ORDER BY ts ROWS UNBOUNDED PRECEDING) AS ep
  FROM flags
),
agg AS (
  SELECT
    mmsi, ep,
    ANY_VALUE(ship_category) AS ship_category,
    MIN(ts) AS start_ts, MAX(ts) AS end_ts, COUNT(*) AS n_points,
    AVG(lat) AS lat, AVG(lon) AS lon,
    ARRAY_AGG(seen_before ORDER BY ts LIMIT 1)[OFFSET(0)] AS start_observed,
    ARRAY_AGG(seen_after ORDER BY ts DESC LIMIT 1)[OFFSET(0)] AS end_observed
  FROM episodes
  WHERE stat
  GROUP BY mmsi, ep
  HAVING TIMESTAMP_DIFF(MAX(ts), MIN(ts), SECOND) / 60 >= @stop_min_duration_min
),
nearest AS (
  SELECT
    a.*, pt.port_id, pt.radius_km,
    ST_DISTANCE(ST_GEOGPOINT(a.lon, a.lat), ST_GEOGPOINT(pt.lon, pt.lat)) / 1000 AS d_km
  FROM agg AS a
  CROSS JOIN `${project}.${raw}.ports` AS pt
  WHERE TRUE
  QUALIFY ROW_NUMBER() OVER (
    PARTITION BY a.mmsi, a.ep
    ORDER BY ST_DISTANCE(ST_GEOGPOINT(a.lon, a.lat), ST_GEOGPOINT(pt.lon, pt.lat))
  ) = 1
)
SELECT
  CONCAT(CAST(mmsi AS STRING), '-', FORMAT_TIMESTAMP('%Y%m%d%H%M', start_ts)) AS stop_id,
  mmsi, ship_category,
  CASE WHEN d_km <= radius_km THEN 'escale'
       WHEN d_km <= @anchorage_radius_km THEN 'mouillage'
       ELSE 'arret_en_mer' END AS kind,
  IF(d_km <= radius_km OR d_km <= @anchorage_radius_km, port_id, NULL) AS port_id,
  ROUND(d_km, 4) AS dist_port_km,
  start_ts, end_ts,
  TIMESTAMP_DIFF(end_ts, start_ts, SECOND) / 60 AS duration_min,
  n_points, lat, lon, start_observed, end_observed
FROM nearest;


CREATE OR REPLACE TABLE `${project}.${clean}.escales` AS
WITH calls AS (
  SELECT
    *,
    LAG(port_id) OVER w AS prev_port,
    TIMESTAMP_DIFF(start_ts, LAG(end_ts) OVER w, SECOND) / 60 AS gap_min
  FROM `${project}.${clean}.arrets`
  WHERE kind = 'escale'
  WINDOW w AS (PARTITION BY mmsi ORDER BY start_ts)
),
numbered AS (
  SELECT
    *,
    SUM(IF(prev_port IS NULL OR port_id != prev_port OR gap_min > @merge_gap_min, 1, 0))
      OVER (PARTITION BY mmsi ORDER BY start_ts ROWS UNBOUNDED PRECEDING) AS call_n
  FROM calls
),
grouped AS (
  SELECT
    mmsi, call_n,
    ANY_VALUE(port_id) AS port_id,
    ANY_VALUE(ship_category) AS ship_category,
    MIN(start_ts) AS arrival_ts,
    MAX(end_ts) AS departure_ts,
    COUNT(*) AS n_stops,
    AVG(lat) AS lat, AVG(lon) AS lon,
    ARRAY_AGG(start_observed ORDER BY start_ts LIMIT 1)[OFFSET(0)] AS arrival_observed,
    ARRAY_AGG(end_observed ORDER BY start_ts DESC LIMIT 1)[OFFSET(0)] AS departure_observed
  FROM numbered
  GROUP BY mmsi, call_n
),
calls2 AS (
  SELECT
    * EXCEPT (call_n),
    CONCAT(CAST(mmsi AS STRING), '-', port_id, '-', FORMAT_TIMESTAMP('%Y%m%d%H%M', arrival_ts)) AS escale_id,
    TIMESTAMP_DIFF(departure_ts, arrival_ts, SECOND) / 3600 AS duration_h,
    LAG(departure_ts) OVER (PARTITION BY mmsi ORDER BY arrival_ts) AS prev_departure_ts
  FROM grouped
),
waits AS (
  -- mouillage du même navire devant le même port, terminé < @wait_link_max_h avant l'arrivée
  SELECT c.escale_id, MIN(a.start_ts) AS anchorage_start_ts
  FROM calls2 AS c
  JOIN `${project}.${clean}.arrets` AS a
    ON a.mmsi = c.mmsi AND a.port_id = c.port_id AND a.kind = 'mouillage'
  WHERE a.end_ts <= c.arrival_ts
    AND a.end_ts >= TIMESTAMP_SUB(c.arrival_ts, INTERVAL CAST(@wait_link_max_h * 3600 AS INT64) SECOND)
    AND (c.prev_departure_ts IS NULL OR a.start_ts >= c.prev_departure_ts)
  GROUP BY c.escale_id
),
etas AS (
  -- dernière ETA déclarée entre @eta_lookback_h et @eta_min_lead_h heures avant l'arrivée
  SELECT c.escale_id, ARRAY_AGG(d.eta_declared ORDER BY d.ts DESC LIMIT 1)[OFFSET(0)] AS eta
  FROM calls2 AS c
  JOIN `${project}.${clean}.navires_declarations` AS d
    ON d.mmsi = c.mmsi AND d.eta_declared IS NOT NULL
  WHERE d.ts <= TIMESTAMP_SUB(c.arrival_ts, INTERVAL CAST(@eta_min_lead_h * 3600 AS INT64) SECOND)
    AND d.ts >= TIMESTAMP_SUB(c.arrival_ts, INTERVAL CAST(@eta_lookback_h * 3600 AS INT64) SECOND)
  GROUP BY c.escale_id
),
final AS (
  SELECT
    c.*, p.port_name, w.anchorage_start_ts, e.eta,
    TIMESTAMP_DIFF(c.arrival_ts, e.eta, SECOND) / 3600 AS raw_gap_h
  FROM calls2 AS c
  LEFT JOIN waits AS w USING (escale_id)
  LEFT JOIN etas AS e USING (escale_id)
  LEFT JOIN `${project}.${raw}.ports` AS p ON p.port_id = c.port_id
)
SELECT
  escale_id, mmsi, ship_category, port_id, port_name, arrival_ts, departure_ts,
  duration_h, n_stops, anchorage_start_ts,
  COALESCE(TIMESTAMP_DIFF(arrival_ts, anchorage_start_ts, SECOND) / 3600, 0) AS wait_h,
  IF(ABS(raw_gap_h) <= @eta_max_abs_gap_h, eta, NULL) AS declared_eta,
  IF(ABS(raw_gap_h) <= @eta_max_abs_gap_h, raw_gap_h, NULL) AS eta_gap_h,
  arrival_observed, departure_observed, lat, lon, prev_departure_ts
FROM final;

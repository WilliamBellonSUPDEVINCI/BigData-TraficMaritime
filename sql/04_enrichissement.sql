-- =============================================================================
-- 04 — Positions propres enrichies et segmentées → ais_clean.positions
--   * caractéristiques du navire (dernière valeur connue)
--   * libellé du statut de navigation
--   * port le plus proche (ST_DISTANCE) et indicateur « dans le port »
--   * météo marine à l'heure et à la cellule de grille (@weather_res degrés)
--   * segmentation des trajectoires (nouveau segment si écart > @gap_new_segment_min)
-- Table partitionnée (position_date, ou _ingest_date en Sandbox) et clusterisée par mmsi.
-- Équivalent pandas : src/transform/enrichment.py (enrich_positions).
-- =============================================================================

CREATE OR REPLACE TABLE `${project}.${clean}.positions`
${positions_partition}
AS
WITH clean AS (
  SELECT ts, position_date, mmsi, lat, lon, sog, cog, heading, nav_status_code,
         _source, _ingested_at, _ingest_date, _run_id
  FROM `${project}.${clean}._positions_flagged`
  WHERE position_date BETWEEN @start_date AND @end_date
    AND reject_reason IS NULL
),
with_vessel AS (
  SELECT
    c.*,
    COALESCE(v.ship_category, 'unknown') AS ship_category,
    v.length, v.draught,
    n.label_fr AS nav_status_label
  FROM clean AS c
  LEFT JOIN `${project}.${clean}.navires` AS v USING (mmsi)
  LEFT JOIN `${project}.${clean}.ref_codes` AS n
    ON n.domain = 'nav_status' AND n.raw_value = CAST(c.nav_status_code AS STRING)
),
nearest_port AS (
  SELECT
    w.*,
    p.port_id,
    ST_DISTANCE(ST_GEOGPOINT(w.lon, w.lat), ST_GEOGPOINT(p.lon, p.lat)) / 1000 AS dist_port_km,
    p.radius_km
  FROM with_vessel AS w
  CROSS JOIN `${project}.${raw}.ports` AS p
  WHERE TRUE
  QUALIFY ROW_NUMBER() OVER (
    PARTITION BY w.mmsi, w.ts
    ORDER BY ST_DISTANCE(ST_GEOGPOINT(w.lon, w.lat), ST_GEOGPOINT(p.lon, p.lat))
  ) = 1
),
with_weather AS (
  SELECT
    np.* EXCEPT (radius_km, dist_port_km),
    ROUND(np.dist_port_km, 4) AS dist_port_km,
    np.dist_port_km <= np.radius_km AS in_port,
    wx.wave_height_m,
    wx.wind_speed_kn
  FROM nearest_port AS np
  LEFT JOIN (
    SELECT time, ROUND(cell_lat, 6) AS clat, ROUND(cell_lon, 6) AS clon,
           wave_height_m, wind_speed_kn
    FROM `${project}.${raw}.weather_hourly`
    WHERE TRUE
    QUALIFY ROW_NUMBER() OVER (
      PARTITION BY time, ROUND(cell_lat, 6), ROUND(cell_lon, 6) ORDER BY _ingested_at DESC) = 1
  ) AS wx
    ON wx.time = TIMESTAMP_TRUNC(np.ts, HOUR)
   AND wx.clat = ROUND(FLOOR(np.lat / @weather_res) * @weather_res + @weather_res / 2, 6)
   AND wx.clon = ROUND(FLOOR(np.lon / @weather_res) * @weather_res + @weather_res / 2, 6)
),
gaps AS (
  SELECT
    *,
    TIMESTAMP_DIFF(ts, LAG(ts) OVER w, SECOND) / 60 AS gap_prev_min,
    ST_DISTANCE(ST_GEOGPOINT(lon, lat),
                ST_GEOGPOINT(LAG(lon) OVER w, LAG(lat) OVER w)) / 1000 AS raw_step_km
  FROM with_weather
  WINDOW w AS (PARTITION BY mmsi ORDER BY ts)
),
flags AS (
  SELECT *, (gap_prev_min IS NULL OR gap_prev_min > @gap_new_segment_min) AS new_seg
  FROM gaps
)
SELECT
  * EXCEPT (new_seg, raw_step_km),
  CONCAT(CAST(mmsi AS STRING), '-', CAST(
    SUM(IF(new_seg, 1, 0)) OVER (PARTITION BY mmsi ORDER BY ts ROWS UNBOUNDED PRECEDING)
  AS STRING)) AS segment_id,
  IF(new_seg, 0, COALESCE(raw_step_km, 0)) AS step_km
FROM flags;

-- =============================================================================
-- 02 — Nettoyage spécifique à l'AIS → ais_clean._positions_flagged
-- Chaque ligne reçoit un motif de rejet (NULL = conservée), dans cet ordre :
--   invalid_mmsi     : pas 9 chiffres / MID hors 2xx-7xx / code de test
--   invalid_position : latitude 91, longitude 181 (« non disponible ») ou hors bornes
--   duplicate        : même (mmsi, ts)
--   resampled        : plus d'une position par navire et par fenêtre de @resample_s s
--   speed_jump       : vitesse implicite > @max_implied_speed_kn depuis le point
--                      précédent ET vers le suivant (saut aberrant isolé)
-- Les valeurs « non disponibles » (SOG 102.3, COG 360, heading 511) sont mises à NULL.
-- Équivalent pandas : src/transform/cleaning.py (flag_rejections).
-- =============================================================================

CREATE OR REPLACE TABLE `${project}.${clean}._positions_flagged`
${positions_partition}
AS
WITH base AS (
  SELECT
    ts, position_date, mmsi, lat, lon,
    IF(sog >= @invalid_sog - 1e-6 OR sog > @max_sog_kn OR sog < 0, NULL, sog) AS sog,
    IF(cog >= @invalid_cog OR cog < 0, NULL, cog) AS cog,
    IF(heading >= @invalid_heading OR heading > 359, NULL, heading) AS heading,
    nav_status_code, _source, _ingested_at, _ingest_date, _run_id,
    CASE
      WHEN mmsi NOT BETWEEN 200000000 AND 799999999 OR mmsi IN UNNEST(@test_mmsi)
        THEN 'invalid_mmsi'
      WHEN lat IS NULL OR lon IS NULL OR lat >= @invalid_lat OR lat < -90
           OR lon >= @invalid_lon OR lon < -180
        THEN 'invalid_position'
    END AS r1
  FROM `${project}.${clean}._stg_positions`
  WHERE position_date BETWEEN @start_date AND @end_date
),
dedup AS (
  SELECT *, ROW_NUMBER() OVER (PARTITION BY mmsi, ts ORDER BY _ingested_at) AS rn_ts
  FROM base
  WHERE r1 IS NULL
),
resampled AS (
  SELECT *,
    ROW_NUMBER() OVER (
      PARTITION BY mmsi, DIV(UNIX_SECONDS(ts), @resample_s)
      ORDER BY ts, _ingested_at
    ) AS rn_bucket
  FROM dedup
  WHERE rn_ts = 1
),
neighbours AS (
  SELECT *,
    LAG(lat) OVER w AS plat, LAG(lon) OVER w AS plon, LAG(ts) OVER w AS pts,
    LEAD(lat) OVER w AS nlat, LEAD(lon) OVER w AS nlon, LEAD(ts) OVER w AS nts
  FROM resampled
  WHERE rn_bucket = 1
  WINDOW w AS (PARTITION BY mmsi ORDER BY ts)
),
speeds AS (
  SELECT *,
    SAFE_DIVIDE(ST_DISTANCE(ST_GEOGPOINT(plon, plat), ST_GEOGPOINT(lon, lat)) / 1852,
                TIMESTAMP_DIFF(ts, pts, MILLISECOND) / 3600000) AS v_prev,
    SAFE_DIVIDE(ST_DISTANCE(ST_GEOGPOINT(lon, lat), ST_GEOGPOINT(nlon, nlat)) / 1852,
                TIMESTAMP_DIFF(nts, ts, MILLISECOND) / 3600000) AS v_next
  FROM neighbours
)
SELECT * EXCEPT (r1), r1 AS reject_reason
FROM base WHERE r1 IS NOT NULL
UNION ALL
SELECT * EXCEPT (r1, rn_ts), 'duplicate'
FROM dedup WHERE rn_ts > 1
UNION ALL
SELECT * EXCEPT (r1, rn_ts, rn_bucket), 'resampled'
FROM resampled WHERE rn_bucket > 1
UNION ALL
SELECT * EXCEPT (r1, rn_ts, rn_bucket, plat, plon, pts, nlat, nlon, nts, v_prev, v_next),
  CASE
    WHEN (v_prev > @max_implied_speed_kn AND v_next > @max_implied_speed_kn)
      OR (v_prev > @max_implied_speed_kn AND v_next IS NULL)
      OR (v_prev IS NULL AND v_next > @max_implied_speed_kn)
    THEN 'speed_jump'
  END
FROM speeds;

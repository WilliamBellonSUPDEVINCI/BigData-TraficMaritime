-- =============================================================================
-- 01 — Harmonisation des sources vers un schéma commun
--   * positions DMA/NOAA (ais_raw.positions_hist) + AISStream (ais_raw.positions_live)
--     → ais_clean._stg_positions
--   * champs statiques DMA/NOAA + AISStream ShipStaticData (ais_raw.ship_static)
--     → ais_clean.navires_declarations (changements d'état uniquement)
-- Décodage via ais_clean.ref_codes (chargée depuis src/transform/ais_codes.py).
-- Paramètres : @start_date, @end_date (filtre de partition obligatoire).
-- Équivalent pandas : src/transform/cleaning.py (harmonize_*).
-- =============================================================================

CREATE OR REPLACE TABLE `${project}.${clean}._stg_positions`
${positions_partition}
AS
WITH unioned AS (
  SELECT ts, position_date, mmsi, lat, lon, sog, cog, heading, nav_status_raw,
         _source, _ingested_at, _ingest_date, _run_id
  FROM `${project}.${raw}.positions_hist`
  WHERE position_date BETWEEN @start_date AND @end_date
  UNION ALL
  SELECT ts, position_date, mmsi, lat, lon, sog, cog, heading, nav_status_raw,
         _source, _ingested_at, _ingest_date, _run_id
  FROM `${project}.${raw}.positions_live`
  WHERE position_date BETWEEN @start_date AND @end_date
)
SELECT
  u.ts, u.position_date, u.mmsi,
  CAST(u.lat AS FLOAT64) AS lat, CAST(u.lon AS FLOAT64) AS lon,
  CAST(u.sog AS FLOAT64) AS sog, CAST(u.cog AS FLOAT64) AS cog,
  CAST(u.heading AS FLOAT64) AS heading,
  COALESCE(r.code, 15) AS nav_status_code,               -- 15 = non défini
  u._source, u._ingested_at, u._ingest_date, u._run_id
FROM unioned AS u
LEFT JOIN `${project}.${clean}.ref_codes` AS r
  ON r.domain = 'nav_status' AND r.raw_value = LOWER(TRIM(u.nav_status_raw));


CREATE OR REPLACE TABLE `${project}.${clean}.navires_declarations` AS
WITH src AS (
  SELECT ts, mmsi, name, imo, callsign, ship_type_raw, length, width, draught,
         destination, eta_raw, _source
  FROM `${project}.${raw}.positions_hist`
  WHERE position_date BETWEEN @start_date AND @end_date
  UNION ALL
  SELECT ts, mmsi, name, imo, callsign, ship_type_raw, length, width, draught,
         destination, eta_raw, _source
  FROM `${project}.${raw}.ship_static`
  WHERE DATE(ts) BETWEEN @start_date AND @end_date
),
norm AS (
  SELECT
    s.ts, s.mmsi,
    IF(LOWER(TRIM(s.name)) IN ('unknown', 'undefined', ''), NULL, TRIM(s.name)) AS name,
    IF(LOWER(TRIM(s.imo)) IN ('unknown', 'undefined', ''), NULL, TRIM(s.imo)) AS imo,
    IF(LOWER(TRIM(s.callsign)) IN ('unknown', 'undefined', ''), NULL, TRIM(s.callsign)) AS callsign,
    CASE
      WHEN s.ship_type_raw IS NULL OR TRIM(s.ship_type_raw) = '' THEN 'unknown'
      WHEN r.category IS NOT NULL THEN r.category
      WHEN SAFE_CAST(s.ship_type_raw AS FLOAT64) IS NULL THEN 'other'  -- libellé inconnu
      ELSE 'unknown'
    END AS ship_category,
    s.length, s.width, s.draught,
    IF(LOWER(TRIM(s.destination)) IN ('unknown', 'undefined', ''), NULL, TRIM(s.destination)) AS destination,
    SAFE.PARSE_TIMESTAMP('%d/%m/%Y %H:%M:%S', s.eta_raw) AS eta_declared,
    s._source
  FROM src AS s
  LEFT JOIN `${project}.${clean}.ref_codes` AS r
    ON r.domain = 'ship_type' AND r.raw_value = LOWER(TRIM(s.ship_type_raw))
)
SELECT *
FROM norm
WHERE name IS NOT NULL OR length IS NOT NULL OR draught IS NOT NULL
   OR destination IS NOT NULL OR eta_declared IS NOT NULL OR ship_category != 'unknown'
-- première apparition de chaque état déclaré (les champs DMA sont répétés sur chaque ligne)
QUALIFY ROW_NUMBER() OVER (
  PARTITION BY mmsi, name, ship_category, length, width, draught, destination, eta_declared
  ORDER BY ts
) = 1;

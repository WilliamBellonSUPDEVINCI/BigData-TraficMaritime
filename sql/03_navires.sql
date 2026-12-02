-- =============================================================================
-- 03 — Caractéristiques des navires : dernière valeur connue par MMSI
--   → ais_clean.navires (une ligne par navire)
-- Équivalent pandas : src/transform/enrichment.py (build_vessels).
-- =============================================================================

CREATE OR REPLACE TABLE `${project}.${clean}.navires` AS
WITH last_values AS (
  SELECT
    mmsi,
    ARRAY_AGG(name IGNORE NULLS ORDER BY ts DESC LIMIT 1)[SAFE_OFFSET(0)] AS name,
    ARRAY_AGG(imo IGNORE NULLS ORDER BY ts DESC LIMIT 1)[SAFE_OFFSET(0)] AS imo,
    ARRAY_AGG(callsign IGNORE NULLS ORDER BY ts DESC LIMIT 1)[SAFE_OFFSET(0)] AS callsign,
    ARRAY_AGG(NULLIF(ship_category, 'unknown') IGNORE NULLS ORDER BY ts DESC LIMIT 1)[SAFE_OFFSET(0)] AS ship_category,
    ARRAY_AGG(IF(length > 0, length, NULL) IGNORE NULLS ORDER BY ts DESC LIMIT 1)[SAFE_OFFSET(0)] AS length,
    ARRAY_AGG(IF(width > 0, width, NULL) IGNORE NULLS ORDER BY ts DESC LIMIT 1)[SAFE_OFFSET(0)] AS width,
    ARRAY_AGG(IF(draught > 0, draught, NULL) IGNORE NULLS ORDER BY ts DESC LIMIT 1)[SAFE_OFFSET(0)] AS draught,
    ARRAY_AGG(destination IGNORE NULLS ORDER BY ts DESC LIMIT 1)[SAFE_OFFSET(0)] AS destination,
    MAX(ts) AS last_seen_static
  FROM `${project}.${clean}.navires_declarations`
  GROUP BY mmsi
)
SELECT
  v.mmsi, v.name, v.imo, v.callsign,
  COALESCE(v.ship_category, 'unknown') AS ship_category,
  c.label_fr AS ship_category_fr,
  v.length, v.width, v.draught, v.destination, v.last_seen_static
FROM last_values AS v
LEFT JOIN `${project}.${clean}.ref_codes` AS c
  ON c.domain = 'ship_category' AND c.raw_value = COALESCE(v.ship_category, 'unknown');

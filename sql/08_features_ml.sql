-- =============================================================================
-- 08 — Tables de features pour le machine learning (dataset ais_ml)
--   features_eta     : 1 point / @sample_every_min min de chaque approche (≤ @approach_radius_km)
--                      dans les @max_hours_before_arrival h précédant une arrivée observée
--                      d'un trajet complet → cible minutes_restantes
--   features_navires : profil agrégé par navire (K-Means, Isolation Forest)
--   features_arrets  : points immobiles (DBSCAN / HDBSCAN des zones d'arrêt)
-- Équivalent pandas : src/transform/features.py.
-- =============================================================================

CREATE OR REPLACE TABLE `${project}.${ml}.features_eta` AS
WITH pos AS (
  SELECT
    mmsi, ts, lat, lon, sog, cog, ship_category, length, draught, wave_height_m, wind_speed_kn,
    -- vitesse moyenne sur l'heure précédente (fenêtre glissante temporelle)
    AVG(sog) OVER (PARTITION BY mmsi ORDER BY UNIX_MILLIS(ts)
                   RANGE BETWEEN 3599999 PRECEDING AND CURRENT ROW) AS sog_moy_1h
  FROM `${project}.${clean}.positions`
  WHERE position_date BETWEEN @start_date AND @end_date
),
first_seen AS (
  SELECT mmsi, MIN(ts) AS first_ts
  FROM `${project}.${clean}.positions`
  WHERE position_date BETWEEN @start_date AND @end_date
  GROUP BY mmsi
),
calls AS (
  -- trajets complets : départ précédent observé, ou navire suivi depuis tout l'horizon
  SELECT e.escale_id, e.mmsi, e.port_id, e.arrival_ts, e.prev_departure_ts
  FROM `${project}.${clean}.escales` AS e
  JOIN first_seen AS f USING (mmsi)
  WHERE e.arrival_observed
    AND (e.prev_departure_ts IS NOT NULL
         OR f.first_ts <= TIMESTAMP_SUB(e.arrival_ts,
              INTERVAL CAST(@max_hours_before_arrival * 3600 AS INT64) SECOND))
),
joined AS (
  -- chaque position est rattachée à la prochaine arrivée du navire (après le départ précédent)
  SELECT p.*, c.escale_id, c.port_id, c.arrival_ts,
         TIMESTAMP_DIFF(c.arrival_ts, p.ts, MILLISECOND) / 60000 AS minutes_restantes
  FROM pos AS p
  JOIN calls AS c ON c.mmsi = p.mmsi
  WHERE p.ts < c.arrival_ts
    AND (c.prev_departure_ts IS NULL OR p.ts > c.prev_departure_ts)
    AND TIMESTAMP_DIFF(c.arrival_ts, p.ts, MILLISECOND) / 60000
        BETWEEN @min_minutes_before_arrival AND 60 * @max_hours_before_arrival
),
geo AS (
  SELECT
    j.*,
    ST_DISTANCE(ST_GEOGPOINT(j.lon, j.lat), ST_GEOGPOINT(pt.lon, pt.lat)) / 1000 AS dist_port_km,
    pt.lat AS port_lat, pt.lon AS port_lon
  FROM joined AS j
  JOIN `${project}.${raw}.ports` AS pt USING (port_id)
),
sampled AS (
  SELECT *
  FROM geo
  WHERE dist_port_km <= @approach_radius_km
  QUALIFY ROW_NUMBER() OVER (
    PARTITION BY escale_id, DIV(UNIX_SECONDS(ts), 60 * @sample_every_min) ORDER BY ts) = 1
),
bearing AS (
  -- cap initial du navire vers le port (formule orthodromique), en degrés [0, 360)
  SELECT
    s.*,
    DEGREES_BEARING - 360 * FLOOR(DEGREES_BEARING / 360) AS bearing_port_deg
  FROM (
    SELECT
      *,
      ATAN2(
        SIN((port_lon - lon) * ACOS(-1) / 180) * COS(port_lat * ACOS(-1) / 180),
        COS(lat * ACOS(-1) / 180) * SIN(port_lat * ACOS(-1) / 180)
          - SIN(lat * ACOS(-1) / 180) * COS(port_lat * ACOS(-1) / 180)
            * COS((port_lon - lon) * ACOS(-1) / 180)
      ) * 180 / ACOS(-1) AS DEGREES_BEARING
    FROM sampled
  ) AS s
),
waiting AS (
  -- nombre d'AUTRES navires au mouillage devant le port à l'instant ts
  SELECT b.escale_id, b.ts, COUNT(a.stop_id) AS n_attente_port
  FROM bearing AS b
  LEFT JOIN `${project}.${clean}.arrets` AS a
    ON a.port_id = b.port_id AND a.kind = 'mouillage'
   AND a.start_ts <= b.ts AND a.end_ts >= b.ts AND a.mmsi != b.mmsi
  GROUP BY b.escale_id, b.ts
),
declared AS (
  -- ETA déclarée la plus récente (déclaration de moins de @eta_lookback_h heures)
  SELECT b.escale_id, b.ts,
         ARRAY_AGG(d.eta_declared ORDER BY d.ts DESC LIMIT 1)[OFFSET(0)] AS eta
  FROM bearing AS b
  JOIN `${project}.${clean}.navires_declarations` AS d
    ON d.mmsi = b.mmsi AND d.eta_declared IS NOT NULL
   AND d.ts <= b.ts
   AND d.ts >= TIMESTAMP_SUB(b.ts, INTERVAL CAST(@eta_lookback_h * 3600 AS INT64) SECOND)
  GROUP BY b.escale_id, b.ts
)
SELECT
  b.escale_id, b.mmsi, b.port_id, b.ts, b.arrival_ts, b.lat, b.lon, b.ship_category,
  b.dist_port_km, b.sog,
  -- écart angulaire (0-180°) entre la route fond et la direction du port
  IF(b.cog IS NULL, NULL,
     IF(MOD_D > 180, 360 - MOD_D, MOD_D)) AS cap_ecart_deg,
  b.sog_moy_1h, b.length, b.draught,
  EXTRACT(HOUR FROM b.ts) AS heure,
  MOD(EXTRACT(DAYOFWEEK FROM b.ts) + 5, 7) AS jour_semaine,
  b.wave_height_m, b.wind_speed_kn,
  COALESCE(w.n_attente_port, 0) AS n_attente_port,
  IF(ABS(TIMESTAMP_DIFF(d.eta, b.ts, SECOND) / 60) <= 60 * @eta_max_abs_gap_h,
     TIMESTAMP_DIFF(d.eta, b.ts, SECOND) / 60, NULL) AS eta_declaree_min,
  b.minutes_restantes
FROM (
  SELECT *,
    (cog - bearing_port_deg) - 360 * FLOOR((cog - bearing_port_deg) / 360) AS MOD_D
  FROM bearing
) AS b
LEFT JOIN waiting AS w ON w.escale_id = b.escale_id AND w.ts = b.ts
LEFT JOIN declared AS d ON d.escale_id = b.escale_id AND d.ts = b.ts;


CREATE OR REPLACE TABLE `${project}.${ml}.features_navires` AS
WITH base AS (
  SELECT
    mmsi,
    ANY_VALUE(ship_category) AS ship_category,
    ANY_VALUE(length) AS length,
    COUNT(*) AS n_points,
    COUNT(DISTINCT DATE(ts)) AS n_jours,
    1 - AVG(IF(sog >= @stop_speed_kn, 1, 0)) AS part_arret,
    SUM(step_km) AS distance_km,
    AVG(IF(sog >= @stop_speed_kn, sog, NULL)) AS vitesse_moy_kn,
    STDDEV_SAMP(IF(sog >= @stop_speed_kn, sog, NULL)) AS vitesse_std_kn
  FROM `${project}.${clean}.positions`
  WHERE position_date BETWEEN @start_date AND @end_date
  GROUP BY mmsi
),
esc AS (
  SELECT mmsi, COUNT(*) AS n_escales, COUNT(DISTINCT port_id) AS n_ports,
         AVG(duration_h) AS duree_escale_moy_h, AVG(wait_h) AS attente_moy_h
  FROM `${project}.${clean}.escales`
  GROUP BY mmsi
),
stp AS (
  SELECT mmsi, COUNTIF(kind = 'mouillage') AS n_mouillages,
         COUNTIF(kind = 'arret_en_mer') AS n_arrets_mer
  FROM `${project}.${clean}.arrets`
  GROUP BY mmsi
),
dark AS (
  SELECT mmsi, COUNT(*) AS n_silences, MAX(gap_h) AS silence_max_h
  FROM `${project}.${clean}.silences_ais`
  GROUP BY mmsi
)
SELECT
  b.mmsi, b.ship_category, b.length, b.n_points, b.n_jours, b.part_arret, b.distance_km,
  COALESCE(b.vitesse_moy_kn, 0) AS vitesse_moy_kn,
  COALESCE(b.vitesse_std_kn, 0) AS vitesse_std_kn,
  COALESCE(e.n_escales, 0) AS n_escales,
  COALESCE(e.n_ports, 0) AS n_ports,
  COALESCE(e.duree_escale_moy_h, 0) AS duree_escale_moy_h,
  COALESCE(e.attente_moy_h, 0) AS attente_moy_h,
  COALESCE(s.n_mouillages, 0) AS n_mouillages,
  COALESCE(s.n_arrets_mer, 0) AS n_arrets_mer,
  COALESCE(d.n_silences, 0) AS n_silences,
  COALESCE(d.silence_max_h, 0) AS silence_max_h,
  b.distance_km / GREATEST(b.n_jours, 1) AS distance_km_jour,
  COALESCE(e.n_escales, 0) / GREATEST(b.n_jours, 1) AS escales_jour
FROM base AS b
LEFT JOIN esc AS e USING (mmsi)
LEFT JOIN stp AS s USING (mmsi)
LEFT JOIN dark AS d USING (mmsi);


CREATE OR REPLACE TABLE `${project}.${ml}.features_arrets` AS
SELECT mmsi, ts, lat, lon, ship_category, port_id, dist_port_km, in_port
FROM `${project}.${clean}.positions`
WHERE position_date BETWEEN @start_date AND @end_date
  AND sog < @stop_speed_kn;

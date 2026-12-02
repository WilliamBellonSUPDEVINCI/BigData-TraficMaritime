-- =============================================================================
-- 09 — Contrôles qualité (requête SELECT : le résultat est ajouté par load job
--      à ais_clean._dq_results, ce qui fonctionne aussi en Sandbox sans DML)
--   unicite_mmsi_ts        : doublons (mmsi, ts) dans la table propre
--   rejet_<regle>_pct      : % de lignes rejetées par règle de nettoyage
--   heures_sans_donnees    : couverture temporelle par source
--   null_<champ>_pct       : complétude des champs cinématiques
--   volume_chargement      : lignes chargées par exécution (journal _load_log)
-- Équivalent pandas : src/transform/quality.py.
-- =============================================================================

WITH flagged AS (
  SELECT reject_reason
  FROM `${project}.${clean}._positions_flagged`
  WHERE position_date BETWEEN @start_date AND @end_date
),
total AS (SELECT COUNT(*) AS n FROM flagged),
pos AS (
  SELECT mmsi, ts, _source, sog, cog, heading
  FROM `${project}.${clean}.positions`
  WHERE position_date BETWEEN @start_date AND @end_date
),
checks AS (
  SELECT 'unicite_mmsi_ts' AS check_name, 'ais_clean.positions' AS table_name,
         'global' AS dimension,
         CAST(COUNT(*) - COUNT(DISTINCT FORMAT('%d|%t', mmsi, ts)) AS FLOAT64) AS metric_value,
         CAST(0 AS FLOAT64) AS threshold
  FROM pos
  UNION ALL
  -- toutes les règles, même à 0 %
  SELECT CONCAT('rejet_', rule, '_pct'), 'ais_clean._positions_flagged', 'global',
         ROUND(100 * COALESCE(SUM(IF(f.reject_reason = rule, 1, 0)), 0) / GREATEST(ANY_VALUE(total.n), 1), 4),
         IF(rule = 'resampled', NULL, 5.0)
  FROM UNNEST(['invalid_mmsi', 'invalid_position', 'duplicate', 'resampled', 'speed_jump']) AS rule
  CROSS JOIN total
  LEFT JOIN flagged AS f ON f.reject_reason = rule
  GROUP BY rule
  UNION ALL
  SELECT 'heures_sans_donnees', 'ais_clean.positions', _source,
         CAST(TIMESTAMP_DIFF(MAX(h), MIN(h), HOUR) + 1 - COUNT(DISTINCT h) AS FLOAT64), 0.0
  FROM (SELECT _source, TIMESTAMP_TRUNC(ts, HOUR) AS h FROM pos)
  GROUP BY _source
  UNION ALL
  SELECT 'null_sog_pct', 'ais_clean.positions', 'global',
         ROUND(100 * COUNTIF(sog IS NULL) / COUNT(*), 4), 50.0 FROM pos
  UNION ALL
  SELECT 'null_cog_pct', 'ais_clean.positions', 'global',
         ROUND(100 * COUNTIF(cog IS NULL) / COUNT(*), 4), 50.0 FROM pos
  UNION ALL
  SELECT 'null_heading_pct', 'ais_clean.positions', 'global',
         ROUND(100 * COUNTIF(heading IS NULL) / COUNT(*), 4), NULL FROM pos
  UNION ALL
  SELECT 'volume_chargement', target_table, CONCAT(source, '|', run_id),
         CAST(SUM(rows_loaded) AS FLOAT64), 1.0          -- micro-batchs regroupés par exécution
  FROM `${project}.${raw}._load_log`
  GROUP BY target_table, source, run_id
)
SELECT
  @run_id AS run_id, check_name, table_name, dimension, metric_value, threshold,
  CASE
    WHEN threshold IS NULL THEN 'INFO'
    WHEN check_name = 'volume_chargement' THEN IF(metric_value < threshold, 'FAIL', 'OK')
    WHEN metric_value > threshold THEN 'FAIL'
    ELSE 'OK'
  END AS status,
  CURRENT_TIMESTAMP() AS computed_at
FROM checks;

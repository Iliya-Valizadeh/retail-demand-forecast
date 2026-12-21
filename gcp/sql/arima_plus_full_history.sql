-- Full-history monthly retail series (no missing months) in retail_lab.
-- Reads retail.retail_monthly without modifying it.
CREATE OR REPLACE TABLE `{project}.{lab_dataset}.full_history_series` AS
WITH counts AS (
  SELECT
    geo,
    naics_code,
    COUNT(*) AS n_months,
    MIN(ref_month) AS min_m,
    MAX(ref_month) AS max_m
  FROM `{project}.{source_dataset}.retail_monthly`
  GROUP BY geo, naics_code
),
bounds AS (
  SELECT
    MIN(ref_month) AS g_min,
    MAX(ref_month) AS g_max,
    DATE_DIFF(MAX(ref_month), MIN(ref_month), MONTH) + 1 AS full_n
  FROM `{project}.{source_dataset}.retail_monthly`
)
SELECT
  m.ref_month,
  m.geo,
  m.naics_code,
  m.store_type,
  CONCAT(m.geo, ' | ', m.naics_code) AS series_id,
  m.sales_millions
FROM `{project}.{source_dataset}.retail_monthly` m
JOIN counts ct USING (geo, naics_code)
CROSS JOIN bounds b
WHERE ct.n_months = b.full_n
  AND ct.min_m = b.g_min
  AND ct.max_m = b.g_max;

-- Monthly retail sales by province and store type, in millions of dollars.
-- Same filter as forecast.ingest(): unadjusted, total retail sales, positive values only.
-- gcp/bq_pipeline.py fills in {project} and {dataset}.
CREATE OR REPLACE TABLE `{project}.{dataset}.retail_monthly`
CLUSTER BY naics_code, geo
AS
SELECT
  ref_month,
  geo,
  REGEXP_EXTRACT(naics, r'\[([0-9A-Z-]+)\]$') AS naics_code,
  naics AS store_type,
  value_thousands / 1000 AS sales_millions,
  status
FROM `{project}.{dataset}.statcan_20100056`
WHERE adjustment = 'Unadjusted'
  AND sales_type = 'Total retail sales'
  AND value_thousands > 0;

-- Train BigQuery ML ARIMA_PLUS across all full-history series at one rolling origin.
-- Only months on or before {origin_date} are visible to the model.
CREATE OR REPLACE MODEL `{project}.{lab_dataset}.arima_plus_{origin_tag}`
OPTIONS(
  MODEL_TYPE = 'ARIMA_PLUS',
  TIME_SERIES_TIMESTAMP_COL = 'ref_month',
  TIME_SERIES_DATA_COL = 'sales_millions',
  TIME_SERIES_ID_COL = 'series_id',
  DATA_FREQUENCY = 'MONTHLY',
  HORIZON = 6,
  HOLIDAY_REGION = 'CA',
  CLEAN_SPIKES_AND_DIPS = TRUE,
  DECOMPOSE_TIME_SERIES = FALSE
) AS
SELECT
  ref_month,
  series_id,
  sales_millions
FROM `{project}.{lab_dataset}.full_history_series`
WHERE ref_month <= DATE '{origin_date}';

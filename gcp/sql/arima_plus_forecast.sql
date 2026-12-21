-- Score 6-month forecasts from one ARIMA_PLUS origin against actuals and same month last year.
WITH fc AS (
  SELECT
    series_id,
    DATE(forecast_timestamp) AS ref_month,
    DATE_DIFF(DATE(forecast_timestamp), DATE '{origin_date}', MONTH) AS step,
    forecast_value AS pred_millions,
    prediction_interval_lower_bound AS low_millions,
    prediction_interval_upper_bound AS high_millions
  FROM ML.FORECAST(
    MODEL `{project}.{lab_dataset}.arima_plus_{origin_tag}`,
    STRUCT(6 AS horizon, 0.8 AS confidence_level)
  )
)
SELECT
  DATE '{origin_date}' AS origin_month,
  a.geo,
  a.naics_code,
  a.store_type,
  fc.ref_month AS target_month,
  fc.step,
  fc.pred_millions,
  fc.low_millions,
  fc.high_millions,
  a.sales_millions AS actual_millions,
  b.sales_millions AS baseline_millions,
  ABS(fc.pred_millions - a.sales_millions) / a.sales_millions AS ape,
  ABS(b.sales_millions - a.sales_millions) / a.sales_millions AS baseline_ape
FROM fc
JOIN `{project}.{lab_dataset}.full_history_series` a
  ON fc.series_id = a.series_id
  AND fc.ref_month = a.ref_month
JOIN `{project}.{lab_dataset}.full_history_series` b
  ON fc.series_id = b.series_id
  AND DATE_SUB(fc.ref_month, INTERVAL 1 YEAR) = b.ref_month;

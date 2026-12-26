# Claims

Every number in the README comes from one of these files. Each one is written by the script next to it.

- `results.json`: `python forecast.py`, from `raw_statcan_20100056.csv`. The Keras rows need `tensorflow` installed, otherwise those models are skipped and their rows are missing.
- `results_hierarchy.json`: `python hierarchy.py`
- `live_check.json`: `python live_check.py`, which downloads the newest table
- `results_global.json`: `python global_model.py`
- `tuning_global.json`: `python tune_global.py`
- `live_scores.json`: `python score_all_series.py`
- `gcp/reports/`: the scripts in `gcp/`

A source with no file name is a key in `results.json`.

| Claim | Value | Source | Command |
|---|---|---|---|
| Months in the data, none missing, none set aside | 118; 0; 0 | `checks.rows`, `checks.missing_months`, `checks.bad_rows_set_aside` | `python forecast.py` |
| First and last month | 2017-01; 2026-10 | `checks.first`, `checks.last` | `python forecast.py` |
| April to July share of the year | 40.0% | `facts.apr_to_jul_share_pct` | `python forecast.py` |
| May share of the year (the peak month) | 11.4% | `facts.peak_month_share_pct` | `python forecast.py` |
| December sales as a share of May | 55% | `facts.dec_vs_may_pct` | `python forecast.py` |
| Last 12 months of sales | $47.0 billion | `facts.last_12m_billion` | `python forecast.py` |
| Last six months against the same months a year ago | +0.1% | `facts.yoy_last_6m_pct` | `python forecast.py` |
| Ontario share of sales | 33.8% | `facts.ontario_share_pct` | `python forecast.py` |
| Average miss, same month last year; Holt-Winters; Keras LSTM; gradient boosting; Keras network | 2.8%; 3.0%; 3.0%; 3.5%; 4.6% | `results.json#backtest_mape_pct` | `python forecast.py` |
| Average miss in the April to July peak, same order | 3.3%; 3.1%; 2.6%; 4.4%; 4.8% | `backtest_peak_season_mape_pct` | `python forecast.py` |
| Gaps in the README (0.2, 0.2, 0.7 and 1.8 points less than Holt-Winters, Keras LSTM, gradient boosting and Keras network) | 0.2; 0.2; 0.7; 1.8 | Differences of the listed errors in `backtest_mape_pct` (3.0, 3.0, 3.5, 4.6 minus 2.8) | `python forecast.py` |
| Forecasts per method | 144, from 24 starting points | `backtest_forecasts`, `N_ORIGINS` in `forecast.py` | `python forecast.py` |
| Size of the range in the forecast table | 5.0% (80th percentile of test errors) | `within_pct_8_in_10_months` | `python forecast.py` |
| Share of the 144 test forecasts inside that range (111 of 144) | 77.1% against an 80% target | `range_coverage.coverage` | `python forecast.py` |
| LSTM settings: 16 units, 12 month window, 60 epochs, seed 0 | fixed before the test | `keras_lstm`, `LSTM_WINDOW` in `forecast.py` | `python forecast.py` |
| Forecast published 21 December 2026, Nov 2026 to Apr 2027 (millions) | 3864; 2975; 2795; 2590; 3146; 3874 | `forecast_millions` | `python forecast.py` |
| Live check: forecast for Oct 2026, published value, miss, inside the range | 4,230; 4,244.5 (million); 0.3% too low (-0.34%); yes (4,018 to 4,442) | `live_check.json#scored.0` | `python live_check.py` |
| Forecasts were published 17 December 2026 (data through 2026-09, covers Oct 2026 to Mar 2027) and 21 December 2026 (data through 2026-10, covers Nov 2026 to Apr 2027) | 2026-12-17; 2026-09; 2026-12-21; 2026-10 | `published_forecasts.json`, git date of the commit that wrote `results.json` | `git log -1 --format=%cd -- results.json` |
| Province backtest: Canada and Ontario average miss for each base method and approach | see README table | `mape_pct` in `results_hierarchy.json` | `python hierarchy.py` |
| Bottom series for the province forecasts | 8 provinces plus Rest of Canada | `bottom_series` in `results_hierarchy.json` | `python hierarchy.py` |
| Validation limits: month over month between -60% and +150%; revision of an old month at most 5% | -60%; +150%; 5% | `MOM_BOUNDS`, `MAX_REVISION` in `statcan.py` | `python -m pytest tests/test_validation.py` |
| Largest real monthly moves in the history, behind those limits | -40% (New Brunswick and Rest of Canada); +102% (Quebec) | month over month changes of the nine bottom series in `raw_statcan_20100056.csv` | `python -c "import hierarchy as h; p=h.load_panel(); print(p.pct_change().agg(['min','max']).T)"` |
| Google Cloud pipeline: raw rows loaded; rows and store types in the monthly table | 82,386; 66,096; 30 | `raw_rows`, `mart_rows` in `gcp/reports/dry_run.json`; store types from `tests/test_gcp.py` | `python gcp/bq_pipeline.py --dry-run --report gcp/reports/dry_run.json` |
| Google Cloud pipeline: Airflow version in CI; DAG runs on the 22nd at 14:00 UTC | 3.4.1; `0 14 22 * *` | `.github/workflows/tests.yml`; `gcp/dags/retail_forecast_dag.py` | `python -m pytest tests/test_dag.py` (in the airflow CI job) |
| Live BigQuery run, 21 December 2026: places checked; months matched in each; largest difference | 5 (Canada, Ontario, Quebec, British Columbia, Alberta); 118; $0 | `parity` in `gcp/reports/bigquery_run.json` | `python gcp/bq_pipeline.py --project YOUR_PROJECT` |
| Dataform run in BigQuery: checks passed; bytes billed | 2 of 2; 10 MiB | `dataform_run` in `gcp/reports/bigquery_run.json` | `npx @dataform/cli@3.3.0 run gcp/dataform --default-database YOUR_PROJECT` |
| Public record for 350 series: forecasts, series, scored so far | 2,100; 350; 0 | `live_scores.json` | `python publish_all_series.py` then `python score_all_series.py` |
| Canada home improvement, average miss, all 24 starting points: same month last year; Holt-Winters; ARIMA_PLUS; shared model; blend | 2.82%; 2.96%; 3.16%; 3.68%; 2.41% | `canada_444_full_24_origins` in `results_global.json` | `python global_model.py` |
| Canada home improvement, average miss, latest 12 starting points: same order | 2.34%; 3.00%; 3.34%; 3.83%; 2.27% | `canada_444_last_12_origins_held_out` in `results_global.json` | `python global_model.py` |
| Blend against same month last year, latest 12: difference in points and 95% interval | -0.07 (-0.38 to 0.24) | `canada_444_last_12_origins_held_out` in `results_global.json` | `python global_model.py` |
| Blend against same month last year, all 24: difference in points and 95% interval | -0.40 (-0.85 to 0.05) | `canada_444_full_24_origins` in `results_global.json` | `python global_model.py` |
| Blend weights, chosen on the first 12 starting points: same month last year; Holt-Winters; ARIMA_PLUS; shared model | 0.50; 0.35; 0.15; 0.00 | `ensemble_weights_chosen_on_first_12` in `results_global.json` | `python global_model.py` |
| 350 series, Shared model: average miss, all 24; simple rule; latest 12; simple rule | 5.67%; 7.01%; 5.71%; 6.75% | `results_global.json` | `python global_model.py` |
| 350 series, Shared model: series ahead of the simple rule; starting points ahead; forecasts tested | 304 of 350; 24 of 24; 50,400 | `results_global.json#all_series_full_24_origins` | `python global_model.py` |
| 350 series, Shared model: gain over the simple rule in points and 95% interval | 1.33 (0.95 to 1.69) | `results_global.json#all_series_full_24_origins` | `python global_model.py` |
| 350 series, BigQuery ML ARIMA_PLUS: average miss, all 24; simple rule; latest 12; simple rule | 6.00%; 7.01%; 5.78%; 6.75% | `results_global.json` | `python global_model.py` |
| 350 series, BigQuery ML ARIMA_PLUS: series ahead of the simple rule; starting points ahead; forecasts tested | 257 of 350; 22 of 24; 50,400 | `results_global.json#all_series_full_24_origins` | `python global_model.py` |
| 350 series, BigQuery ML ARIMA_PLUS: gain over the simple rule in points and 95% interval | 1.01 (0.73 to 1.28) | `results_global.json#all_series_full_24_origins` | `python global_model.py` |
| 160 series that don't overlap, simple rule: average miss; missed dollars per $100 | 7.63%; $6.92 | `results_leaf_series.json` | `python leaf_series.py` |
| 160 series that don't overlap, ARIMA_PLUS: average miss; missed dollars per $100; series ahead | 6.68%; $5.26; 108 of 160 | `results_leaf_series.json` | `python leaf_series.py` |
| 160 series that don't overlap, shared model: average miss; missed dollars per $100; series ahead | 6.30%; $5.34; 138 of 160 | `results_leaf_series.json` | `python leaf_series.py` |
| Shared model's gain in missed dollars per $100, 95% interval | 1.57 (0.99 to 2.20) | `results_leaf_series.json` | `python leaf_series.py` |
| Settings check on 12 earlier starting points, average miss over the 350 series: chosen settings; same month last year; keeping the 2020 to 2021 months | 6.71%; 8.17%; 7.00% | `average_miss_pct` in `tuning_global.json` | `python tune_global.py` |
| BigQuery ML run: models trained; series; rows written; MB billed | 24; 350; 50,400; 1,208.0 | `gcp/reports/arima_plus_run.json` | `python gcp/bq_arima.py --project YOUR_PROJECT` |

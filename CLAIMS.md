# Claims

Every number in the README comes from `results.json`, which `python forecast.py` writes from
`raw_statcan_20100056.csv`. The Keras rows need `tensorflow` installed, otherwise that model is
skipped and its rows are missing.

| Claim | Value | Source key in `results.json` | Command |
|---|---|---|---|
| Months in the data, none missing, none set aside | 117; 0; 0 | `checks.rows`, `checks.missing_months`, `checks.bad_rows_set_aside` | `python forecast.py` |
| First and last month | 2017-01; 2026-09 | `checks.first`, `checks.last` | `python forecast.py` |
| April to July share of the year | 40.0% | `facts.apr_to_jul_share_pct` | `python forecast.py` |
| May share of the year (the peak month) | 11.4% | `facts.peak_month_share_pct` | `python forecast.py` |
| December sales as a share of May | 55% | `facts.dec_vs_may_pct` | `python forecast.py` |
| Last 12 months of sales | $47.0 billion | `facts.last_12m_billion` | `python forecast.py` |
| Last six months against the same months a year ago | -0.3% | `facts.yoy_last_6m_pct` | `python forecast.py` |
| Ontario share of sales | 33.8% | `facts.ontario_share_pct` | `python forecast.py` |
| Average miss, same month last year; Holt-Winters; gradient boosting; Keras network | 2.8%; 3.0%; 4.2%; 4.8% | `backtest_mape_pct` | `python forecast.py` |
| Average miss in the April to July peak, same order | 3.3%; 3.3%; 5.3%; 5.1% | `backtest_peak_season_mape_pct` | `python forecast.py` |
| Gaps in the README (0.2, 1.4 and 2.0 points less than Holt-Winters, gradient boosting and Keras) | 0.2; 1.4; 2.0 | Differences of the listed errors in `backtest_mape_pct` (3.0, 4.2, 4.8 minus 2.8) | `python forecast.py` |
| Forecasts per method | 144, from 24 starting points | `backtest_forecasts`, `N_ORIGINS` in `forecast.py` | `python forecast.py` |
| Size of the range in the forecast table | 5.0% (80th percentile of test errors) | `within_pct_8_in_10_months` | `python forecast.py` |
| Forecast, Oct 2026 to Mar 2027 (millions) | 4230; 3864; 2975; 2795; 2590; 3146 | `forecast_millions` | `python forecast.py` |

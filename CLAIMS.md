# Claims

Every number in the README comes from `results.json`, `results_hierarchy.json` or `live_check.json`. `python forecast.py` writes the first from
`raw_statcan_20100056.csv`, `python hierarchy.py` the second, and `python live_check.py` the third (it downloads the newest table). The Keras rows need `tensorflow` installed, otherwise that model is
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
| Average miss, same month last year; Holt-Winters; Keras LSTM; gradient boosting; Keras network | 2.8%; 3.0%; 3.2%; 4.2%; 4.8% | `backtest_mape_pct` | `python forecast.py` |
| Average miss in the April to July peak, same order | 3.3%; 3.3%; 2.9%; 5.3%; 5.1% | `backtest_peak_season_mape_pct` | `python forecast.py` |
| Gaps in the README (0.2, 0.4, 1.4 and 2.0 points less than Holt-Winters, Keras LSTM, gradient boosting and Keras network) | 0.2; 0.4; 1.4; 2.0 | Differences of the listed errors in `backtest_mape_pct` (3.0, 3.2, 4.2, 4.8 minus 2.8) | `python forecast.py` |
| Forecasts per method | 144, from 24 starting points | `backtest_forecasts`, `N_ORIGINS` in `forecast.py` | `python forecast.py` |
| Size of the range in the forecast table | 5.0% (80th percentile of test errors) | `within_pct_8_in_10_months` | `python forecast.py` |
| Share of the 144 test forecasts inside that range (110 of 144) | 76.4% against an 80% target | `range_coverage.coverage` | `python forecast.py` |
| LSTM settings: 16 units, 12 month window, 60 epochs, seed 0 | fixed before the test | `keras_lstm`, `LSTM_WINDOW` in `forecast.py` | `python forecast.py` |
| Forecast, Oct 2026 to Mar 2027 (millions) | 4230; 3864; 2975; 2795; 2590; 3146 | `forecast_millions` | `python forecast.py` |
| Live check: forecast for Oct 2026, published value, miss, inside the range | 4,230; 4,244.5 (million); -0.3% (-0.34%); yes (4,018 to 4,442) | `scored[0]` in `live_check.json` | `python live_check.py` |
| Forecast was published 17 December 2026 with data through 2026-09 | 2026-12-17; 2026-09 | `published_forecasts.json`, git date of the commit that wrote `results.json` | `git log -1 --format=%cd -- results.json` |
| Province backtest: Canada and Ontario average miss for each base method and approach | see README table | `mape_pct` in `results_hierarchy.json` | `python hierarchy.py` |
| Bottom series for the province forecasts | 8 provinces plus Rest of Canada | `bottom_series` in `results_hierarchy.json` | `python hierarchy.py` |
| Validation limits: month over month between -60% and +150%; revision of an old month at most 5% | -60%; +150%; 5% | `MOM_BOUNDS`, `MAX_REVISION` in `statcan.py` | `python -m pytest tests/test_validation.py` |
| Largest real monthly moves in the history, behind those limits | -40% (New Brunswick and Rest of Canada); +102% (Quebec) | month over month changes of the nine bottom series in `raw_statcan_20100056.csv` | `python -c "import hierarchy as h; p=h.load_panel(); print(p.pct_change().agg(['min','max']).T)"` |

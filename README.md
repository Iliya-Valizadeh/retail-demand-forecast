# Home improvement sales in Canada: what the next six months look like

By Iliya Valizadeh. Built in December 2026 using public data from Statistics Canada.

![Yearly shape](chart_yearly_shape.png)

## Live check: did the forecast hold?

I published a forecast on 17 December 2026 for October 2026 to March 2027, when the data ended in September. Statistics Canada has since released October 2026, so one of the six months can be scored. No refit was done, so this is a true out of sample test. The forecast was $4,230 million. The published figure is $4,244.5 million, a miss of 0.3%, and it is inside the stated range. One month is a small test and proves little. The other five months are scored automatically when they appear (see "Monthly refresh" below).

<!-- live-check:start -->
| Month | Forecast | Published | Miss | Inside range |
|---|---|---|---|---|
| 2026-10 | $4,230 million | $4,244.5 million | -0.3% | yes (4,018 to 4,442) |
<!-- live-check:end -->

## The short answer

- Spring is the business. April to July brings 40% of the year's sales. May alone brings 11.4%.
- Winter is slow. December sales are about 55% of May.
- Sales are flat. The last six months are 0.1% above the same months a year ago.
- Ontario is a third of the country. It makes up 33.8% of sales.

## The forecast

![Forecast](chart_forecast.png)

| Month | Forecast (Canada) | Likely range |
|---|---|---|
| Nov 2026 | $3.9 billion | 3.7 to 4.1 |
| Dec 2026 | $3.0 billion | 2.8 to 3.1 |
| Jan 2027 | $2.8 billion | 2.7 to 2.9 |
| Feb 2027 | $2.6 billion | 2.5 to 2.7 |
| Mar 2027 | $3.1 billion | 3.0 to 3.3 |
| Apr 2027 | $3.9 billion | 3.7 to 4.1 |

I published this forecast on 21 December 2026, with data through October 2026. The 17 December forecast stays on record in `published_forecasts.json` and is the one being scored for November to March.

In past tests the average miss was 2.8% (mean absolute percentage error). The range column is the forecast plus or minus 5%, which is the 80th percentile of the test errors rounded to a tenth. In that same test 77% of the actual months (111 of 144) landed inside it, a little under the 80% aimed for. The 5% is measured on the same backtest, over 144 forecasts from 24 overlapping starting points, so it is not a fresh test. I left the range at 5% because 77% is close to 80% and the number is easy to state. The data ends in October 2026, which is the latest month Statistics Canada has published.

## Use it as an API

`api.py` serves the forecast over HTTP with FastAPI, so another program can ask for it.

```
pip install fastapi uvicorn
uvicorn api:app
```

Then open `http://127.0.0.1:8000/forecast?geo=Ontario&months=6`, or `/docs` for the
interactive page. It uses the method that did best in the tests. It only gives a likely
range for Canada, because that is the only series the backtest measured, and it says so in
the reply. Bad input gets a clear error: an unknown province returns 404, and asking for
more than a year ahead returns 422. Five tests in `tests/test_api.py` check this and check
that the API gives the same numbers as the script.

It also runs in Docker:

```
docker build -t forecast-api .
docker run -p 8000:8000 forecast-api
```

CI builds the image on every push, starts it, and calls it to check the first forecast month and the 404 for an unknown province.

## Provinces that add up to Canada

I forecast eight provinces plus "Rest of Canada" (Canada minus those eight: Newfoundland and Labrador, Saskatchewan and the territories, where Statistics Canada hides some months). Then I made the parts add up to Canada two ways: bottom-up (add the nine forecasts) and an optimal combination (a least squares fix applied to all ten forecasts). Average miss over the same 144 test forecasts per series:

| Base method | Approach | Canada | Ontario |
|---|---|---|---|
| Same month last year | as forecast, bottom-up, or optimal | 2.8% | 4.4% |
| Holt-Winters | as forecast | 3.0% | 4.7% |
| Holt-Winters | bottom-up | 2.9% | 4.7% |
| Holt-Winters | optimal | 3.0% | 4.8% |
| Gradient boosting | as forecast | 3.5% | 4.7% |
| Gradient boosting | bottom-up | 4.2% | 4.7% |
| Gradient boosting | optimal | 3.5% | 4.5% |

Making the parts add up changed little, and bottom-up made gradient boosting worse for Canada (4.2% against 3.5%). The simple method already adds up, because last year's provinces sum to last year's Canada. Ontario is harder than Canada for every method. The province forecasts are in `results_hierarchy.json`.

## Monthly refresh

A GitHub Actions workflow (`refresh.yml`) runs on the 25th of each month. It downloads the table from the Statistics Canada web data service, checks it, refits, scores the published forecast against any new month, and opens a pull request with the new numbers. The checks reject the table, and no pull request opens, if a column is missing, a month is repeated or missing, a value is empty, zero or negative, a month moves by more than minus 60% or plus 150%, or an old month was revised by more than 5%. Each refit adds a new frozen forecast to `published_forecasts.json`, and old ones are never edited. `python live_check.py` runs the check by hand.

## Run it on Google Cloud: BigQuery, Dataform and Airflow

The same pipeline also runs on Google Cloud, in [`gcp/`](gcp/). `gcp/bq_pipeline.py` loads the Statistics Canada table into BigQuery (82,386 rows), builds a monthly sales table with SQL (66,096 rows, 30 store types), checks that this table gives the same home improvement series as the pandas code, and writes the next six months to a `forecasts` table. The Airflow DAG in `gcp/dags/` runs those five steps in order on the 22nd of each month, and stops before anything changes if the new table fails a check. The same SQL is also a Dataform table in `gcp/dataform/`, with checks for one row per month, place and store type, no empty keys, and no zero or negative sales.

On 21 December 2026 I ran it on BigQuery in my own Google Cloud project. BigQuery returned the same home improvement series as pandas for Canada, Ontario, Quebec, British Columbia and Alberta in all 118 months, with a largest difference of $0. Dataform then rebuilt the table in BigQuery, both of its checks passed, and the series still matched. The Dataform run billed 10 MiB. The results are in [`gcp/reports/bigquery_run.json`](gcp/reports/bigquery_run.json).

In CI, Airflow 3.4.1 runs the whole DAG in dry-run mode, where the BigQuery steps write local files, and Dataform compiles the SQL. A test fails if the SQL file and the Dataform file stop matching.

```bash
python gcp/bq_pipeline.py --dry-run                # no Google account needed
python gcp/bq_pipeline.py --project YOUR_PROJECT   # writes to BigQuery dataset "retail"
```

## What I would do next

With a team's own sales I would forecast by store and department, then add weather and promotions. Industry totals hide most of what matters at that level.

## What I did not do

This is industry data for all home improvement stores in Canada. It is not Home Depot data, and I do not know Home Depot's numbers. A real forecast for a team would start with their own sales.

## How it was built

1. The ingestion step reads the table and checks it. There are 118 months, none missing, and no bad rows. Anything bad would be set aside and counted.
2. I compared five methods: "same month last year", Holt-Winters smoothing, gradient boosting, a small Keras neural network (one hidden layer of 8 units) and a Keras LSTM (16 units, on the last 12 months scaled by their seasonal index). The LSTM settings were fixed before the test and not tuned. Each one was tested on 144 forecasts made from 24 different starting points, using only data available at the time.
3. The simple method had the smallest error. It missed by 2.8% on average, 0.2 points less than Holt-Winters (3.0%), 0.2 less than the Keras LSTM (3.0%), 0.7 less than gradient boosting (3.5%) and 1.8 less than the Keras network (4.6%). The LSTM now ties Holt-Winters. Nine years of monthly data is not enough for the learned models to find more than the yearly pattern, so I kept the simple one. The two other learned models did worst, most likely because they have about 100 monthly points to learn from and the 2020 to 2021 swings broke the pattern. In the peak season (spring) gradient boosting missed by 4.4% and the Keras network by 4.8%, both behind the simple method at 3.3% and Holt-Winters at 3.1%. The LSTM did best in that season, at 2.6%, but that is one season in 24 overlapping tests, so I would not read much into it.

The Keras models need `tensorflow` and are skipped if it is not installed. The script also runs on other provinces and industries, for example `--geo Ontario --code 445` for grocery stores.

Every number above is listed with its source in [CLAIMS.md](CLAIMS.md).

Run it yourself:

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
.venv/Scripts/python forecast.py
.venv/Scripts/pytest
```

Source: Statistics Canada, Table 20-10-0056-01, Retail trade sales by industry (NAICS 444, unadjusted).

## About me

I am a third year Data Science student at York University in Toronto. My other projects are a [question answering tool for bank reports](https://github.com/Iliya-Valizadeh/bank-filings-rag) (RAG pipeline, FAISS, Python) and a [credit default model](https://github.com/Iliya-Valizadeh/credit-risk-scorecard) (LightGBM, SHAP).

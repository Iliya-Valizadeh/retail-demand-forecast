# Home improvement sales in Canada: what the next six months look like

By Iliya Valizadeh. Built in December 2026 using public data from Statistics Canada.

![Yearly shape](chart_yearly_shape.png)

## The short answer

- Spring is the business. April to July brings 40% of the year's sales. May alone brings 11.4%.
- Winter is slow. December sales are about 55% of May.
- Sales are flat. The last six months are 0.3% below the same months a year ago.
- Ontario is a third of the country. It makes up 33.8% of sales.

## The forecast

![Forecast](chart_forecast.png)

| Month | Forecast (Canada) | Likely range |
|---|---|---|
| Oct 2026 | $4.2 billion | 4.0 to 4.4 |
| Nov 2026 | $3.9 billion | 3.7 to 4.1 |
| Dec 2026 | $3.0 billion | 2.8 to 3.1 |
| Jan 2027 | $2.8 billion | 2.7 to 2.9 |
| Feb 2027 | $2.6 billion | 2.5 to 2.7 |
| Mar 2027 | $3.1 billion | 3.0 to 3.3 |

In past tests the average miss was 2.8% (mean absolute percentage error). 8 out of 10 months landed within 5%, and the range column uses that 5%, which is the 80th percentile of the test errors. That 5% is measured on the same backtest the 8 out of 10 comes from, over 144 forecasts from 24 overlapping starting points, so it is not a fresh test. The data ends in September 2026, which is the latest month Statistics Canada has published.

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

## What I would do next

With a team's own sales I would forecast by store and department, then add weather and promotions. Industry totals hide most of what matters at that level.

## What I did not do

This is industry data for all home improvement stores in Canada. It is not Home Depot data, and I do not know Home Depot's numbers. A real forecast for a team would start with their own sales.

## How it was built

1. The ingestion step reads the table and checks it. There are 117 months, none missing, and no bad rows. Anything bad would be set aside and counted.
2. I compared four methods: "same month last year", Holt-Winters smoothing, gradient boosting, and a small Keras neural network (one hidden layer of 8 units). Each one was tested on 144 forecasts made from 24 different starting points, using only data available at the time.
3. The simple method had the smallest error. It missed by 2.8% on average, 0.2 points less than Holt-Winters (3.0%), 1.4 less than gradient boosting (4.2%) and 2.0 less than the Keras network (4.8%). Nine years of monthly data is not enough for the learned models to find more than the yearly pattern, so I kept the simple one. The two learned models did worst, most likely because they have about 100 monthly points to learn from and the 2020 to 2021 swings broke the pattern. In the peak season (spring) the Keras network missed by 5.1%, a little better than gradient boosting at 5.3%, and still behind the simple method at 3.3%.

The code is one short script with four tests. The Keras model needs `tensorflow` and is skipped if it is not installed. It also runs on other provinces and industries, for example `--geo Ontario --code 445` for grocery stores.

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

"""A small web API that serves the forecast.

Run:   uvicorn api:app --reload
Then:  http://127.0.0.1:8000/forecast?geo=Ontario&months=6
Docs:  http://127.0.0.1:8000/docs

It uses the method that won the backtest in forecast.py ("same month last year"). The
likely range (plus or minus 5%) was measured only for Canada, NAICS 444, so the API
returns a range only for that series and says so for any other.
"""

from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

import forecast

BAND_PCT = 5.0  # 80th percentile of backtest misses, Canada, NAICS 444 (results.json)
app = FastAPI(title="Home improvement sales forecast", version="1.0")


@lru_cache(maxsize=1)
def _raw() -> pd.DataFrame:
    return pd.read_csv(forecast.HERE / "raw_statcan_20100056.csv", encoding="utf-8-sig")


@lru_cache(maxsize=64)
def _series(geo: str, code: str):
    raw = _raw()
    naics = "North American Industry Classification System (NAICS)"
    if not ((raw.GEO == geo) & raw[naics].str.contains(f"[{code}]", regex=False)).any():
        raise HTTPException(404, f"No data for geo={geo!r} and code={code!r}. See /geos.")
    s, checks = forecast.ingest(geo, code)
    if checks["missing_months"] or len(s) < 24:
        raise HTTPException(422, f"Series {geo!r} {code!r} has gaps or under two years of data.")
    return s


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/geos")
def geos() -> dict:
    return {"geos": sorted(_raw().GEO.unique().tolist())}


@app.get("/forecast")
def get_forecast(
    geo: str = "Canada",
    code: str = Query("444", pattern=r"^\d{3}$", description="NAICS code, for example 444 or 445"),
    months: int = Query(6, ge=1, le=12),
) -> dict:
    s = _series(geo, code)
    values = forecast.seasonal_naive(s, months)
    has_band = geo == "Canada" and code == "444"
    rows = []
    for i, v in enumerate(values):
        row = {"month": str(s.index[-1] + i + 1), "millions": round(float(v), 1)}
        if has_band:
            row["low"] = round(float(v) * (1 - BAND_PCT / 100), 1)
            row["high"] = round(float(v) * (1 + BAND_PCT / 100), 1)
        rows.append(row)
    return {
        "geo": geo,
        "code": code,
        "method": "same month last year",
        "data_ends": str(s.index[-1]),
        "range_note": "plus or minus 5%, from the Canada backtest"
        if has_band
        else "no range: the backtest was run only for Canada, code 444",
        "forecast": rows,
    }

"""Run the forecast pipeline on BigQuery.

Steps, in order. The Airflow DAG in gcp/dags calls the same functions.
1. clean_raw: read the StatCan CSV and keep the columns we use, with simple names.
2. load_raw: load it into BigQuery (table statcan_20100056, replaced each run).
3. build_mart: run gcp/sql/retail_monthly.sql to make the monthly sales table.
4. check_parity: read the hardware series back from BigQuery and compare it with the
   pandas series that forecast.py uses. They must match to the dollar.
5. publish_forecast: run the backtest on the BigQuery series, pick the model with the
   smallest average miss (Keras models left out, see the function), and write the next
   6 months to the forecasts table.

Dry run (--dry-run or project=None) writes CSV files to gcp/out instead of BigQuery, so
the same code runs in CI with no Google account.

Usage:
    python gcp/bq_pipeline.py --project MY_PROJECT
    python gcp/bq_pipeline.py --dry-run
"""

import argparse
import io
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

RAW_CSV = ROOT / "raw_statcan_20100056.csv"
OUT = HERE / "out"
DATASET = "retail"
LOCATION = "US"
NAICS_COL = "North American Industry Classification System (NAICS)"

RAW_COLUMNS = {
    "REF_DATE": "ref_month",
    "GEO": "geo",
    NAICS_COL: "naics",
    "Sales": "sales_type",
    "Adjustments": "adjustment",
    "VALUE": "value_thousands",
    "STATUS": "status",
}
RAW_SCHEMA = [("ref_month", "DATE"), ("geo", "STRING"), ("naics", "STRING"),
              ("sales_type", "STRING"), ("adjustment", "STRING"),
              ("value_thousands", "FLOAT64"), ("status", "STRING")]
FORECAST_SCHEMA = [("run_date", "DATE"), ("geo", "STRING"), ("naics_code", "STRING"),
                   ("month", "DATE"), ("model", "STRING"), ("forecast_millions", "FLOAT64"),
                   ("low_millions", "FLOAT64"), ("high_millions", "FLOAT64")]


def clean_raw(path=RAW_CSV):
    d = pd.read_csv(path, encoding="utf-8-sig", usecols=list(RAW_COLUMNS))
    d = d.rename(columns=RAW_COLUMNS)
    d["ref_month"] = pd.to_datetime(d.ref_month, format="%Y-%m").dt.date
    return d[[c for c, _ in RAW_SCHEMA]]


def _client(project):
    from google.cloud import bigquery
    return bigquery.Client(project=project, location=LOCATION)


def _load(df, project, table, schema):
    """Replace a BigQuery table with df. In a dry run, write gcp/out/<table>.csv."""
    if project is None:
        OUT.mkdir(exist_ok=True)
        df.to_csv(OUT / f"{table}.csv", index=False)
        return len(df)
    from google.cloud import bigquery
    client = _client(project)
    client.create_dataset(f"{project}.{DATASET}", exists_ok=True)
    cfg = bigquery.LoadJobConfig(
        schema=[bigquery.SchemaField(n, t) for n, t in schema],
        source_format=bigquery.SourceFormat.CSV, skip_leading_rows=1,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE)
    buf = io.BytesIO(df.to_csv(index=False).encode("utf-8"))
    job = client.load_table_from_file(buf, f"{project}.{DATASET}.{table}", job_config=cfg)
    job.result()
    return client.get_table(f"{project}.{DATASET}.{table}").num_rows


def load_raw(project, path=RAW_CSV):
    return _load(clean_raw(path), project, "statcan_20100056", RAW_SCHEMA)


def mart_sql(project):
    sql = (HERE / "sql" / "retail_monthly.sql").read_text(encoding="utf-8")
    return sql.replace("{project}", project or "local").replace("{dataset}", DATASET)


def _mart_local(raw):
    """The same filter as retail_monthly.sql, in pandas, for dry runs."""
    d = raw[(raw.adjustment == "Unadjusted") & (raw.sales_type == "Total retail sales")
            & (raw.value_thousands > 0)].copy()
    d["naics_code"] = d.naics.str.extract(r"\[([0-9A-Z-]+)\]$", expand=False)
    d["store_type"] = d.naics
    d["sales_millions"] = d.value_thousands / 1000
    return d[["ref_month", "geo", "naics_code", "store_type", "sales_millions", "status"]]


def build_mart(project):
    if project is None:
        m = _mart_local(pd.read_csv(OUT / "statcan_20100056.csv", parse_dates=["ref_month"]))
        m.to_csv(OUT / "retail_monthly.csv", index=False)
        return len(m)
    client = _client(project)
    client.query(mart_sql(project)).result()
    return client.get_table(f"{project}.{DATASET}.retail_monthly").num_rows


def read_series(project, geo="Canada", code="444"):
    """Monthly sales in millions for one place and store type, from the mart."""
    if project is None:
        m = pd.read_csv(OUT / "retail_monthly.csv", parse_dates=["ref_month"], dtype={"naics_code": str})
        m = m[(m.geo == geo) & (m.naics_code == code)]
    else:
        from google.cloud import bigquery
        q = (f"SELECT ref_month, sales_millions FROM `{project}.{DATASET}.retail_monthly` "
             "WHERE geo = @geo AND naics_code = @code ORDER BY ref_month")
        cfg = bigquery.QueryJobConfig(query_parameters=[
            bigquery.ScalarQueryParameter("geo", "STRING", geo),
            bigquery.ScalarQueryParameter("code", "STRING", code)])
        m = _client(project).query(q, job_config=cfg).to_dataframe(create_bqstorage_client=False)
    s = pd.Series(m.sales_millions.to_numpy(dtype=float),
                  index=pd.PeriodIndex(pd.to_datetime(m.ref_month), freq="M"))
    return s.sort_index()


def check_parity(project, geos=("Canada", "Ontario", "Quebec", "British Columbia", "Alberta"),
                 code="444", path=RAW_CSV):
    """Compare the BigQuery series with forecast.ingest() on the same CSV. Raise if any
    month is missing on one side or differs."""
    import forecast
    out = {}
    for geo in geos:
        bq = read_series(project, geo, code)
        pdx, _ = forecast.ingest(geo, code, path)
        pdx = pdx.dropna()
        pdx = pdx[pdx > 0]
        joined = pd.concat({"bq": bq, "pandas": pdx}, axis=1)
        diff = (joined.bq - joined.pandas).abs()
        out[geo] = {"months_bq": int(len(bq)), "months_pandas": int(len(pdx)),
                    "months_missing_either_side": int(joined.isna().any(axis=1).sum()),
                    "max_abs_diff_millions": round(float(diff.max()), 6)}
        if out[geo]["months_missing_either_side"] or out[geo]["max_abs_diff_millions"] > 1e-6:
            raise ValueError(f"parity failed for {geo}: {out[geo]}")
    return out


def publish_forecast(project, geo="Canada", code="444", run_date=None):
    """Keras models are left out here. They never had the smallest average miss in the
    full backtest (results.json), and they add about 9 minutes to every run."""
    import forecast
    fast = {k: f for k, f in forecast.MODELS.items() if not k.startswith("Keras")}
    s = read_series(project, geo, code)
    b = forecast.backtest(s, fast)
    miss = b.groupby("model").ape.mean()
    best = miss.idxmin()
    width = float(b[b.model == best].ape.quantile(0.8))
    pred = fast[best](s, forecast.HORIZON)
    months = [(s.index[-1] + i + 1).to_timestamp().date() for i in range(forecast.HORIZON)]
    fc = pd.DataFrame({
        "run_date": run_date or date.today(), "geo": geo, "naics_code": code,
        "month": months, "model": best,
        "forecast_millions": [round(float(v), 1) for v in pred],
        "low_millions": [round(float(v) * (1 - width), 1) for v in pred],
        "high_millions": [round(float(v) * (1 + width), 1) for v in pred]})
    _load(fc, project, "forecasts", FORECAST_SCHEMA)
    return {"model": best, "avg_miss_pct": round(float(miss[best]) * 100, 1),
            "range_pct": round(width * 100, 1), "last_actual": str(s.index[-1]),
            "forecast": {str(m)[:7]: v for m, v in zip(months, fc.forecast_millions)}}


def run(project):
    report = {"project": project or "dry-run", "raw_rows": load_raw(project)}
    report["mart_rows"] = build_mart(project)
    report["parity"] = check_parity(project)
    report["forecast"] = publish_forecast(project)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", help="write the run report to this JSON file")
    a = ap.parse_args()
    if not a.dry_run and not a.project:
        ap.error("give --project or --dry-run")
    rep = run(None if a.dry_run else a.project)
    text = json.dumps(rep, indent=2, default=str)
    if a.report:
        Path(a.report).write_text(text + "\n", encoding="utf-8")
    print(text)

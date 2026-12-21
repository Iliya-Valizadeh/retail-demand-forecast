"""Run the 24-origin BigQuery ML ARIMA_PLUS rolling backtest in dataset retail_lab.

Reads retail.retail_monthly (never alters it), writes all new models and tables to
retail_lab, and saves the per-origin backtest table to gcp/reports/arima_plus_backtest.csv.

Usage:
    python gcp/bq_arima.py --project YOUR_PROJECT
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent
SQL_DIR = HERE / "sql"
REPORTS = HERE / "reports"
sys.path.insert(0, str(ROOT))

SOURCE_DATASET = "retail"
LAB_DATASET = "retail_lab"
LOCATION = "US"
HORIZON = 6
N_ORIGINS = 24


def render_sql(name, **params):
    sql = (SQL_DIR / name).read_text(encoding="utf-8")
    for k, v in params.items():
        sql = sql.replace("{" + k + "}", str(v))
    return sql


def backtest_origins(last_month="2026-10", n_origins=N_ORIGINS, horizon=HORIZON):
    """Exact same 24 rolling origins as forecast.py (2024-05 through 2026-04)."""
    end = pd.Period(last_month, freq="M")
    first = end - horizon - (n_origins - 1)
    return [first + k for k in range(n_origins)]


def run_backtest(project, max_models=30):
    from google.cloud import bigquery

    client = bigquery.Client(project=project, location=LOCATION)
    ds = bigquery.Dataset(f"{project}.{LAB_DATASET}")
    ds.location = LOCATION
    client.create_dataset(ds, exists_ok=True)

    # 1. Build full_history_series table in retail_lab
    q_full = render_sql("arima_plus_full_history.sql", project=project,
                        source_dataset=SOURCE_DATASET, lab_dataset=LAB_DATASET)
    j_full = client.query(q_full)
    j_full.result()
    bytes_billed = int(j_full.total_bytes_billed or 0)

    bounds = list(client.query(
        f"SELECT MAX(ref_month) AS last_m, COUNT(DISTINCT series_id) AS n_series "
        f"FROM `{project}.{LAB_DATASET}.full_history_series`"
    ).result())[0]
    last_month = str(bounds["last_m"])[:7]
    n_series = int(bounds["n_series"])
    origins = backtest_origins(last_month)
    if len(origins) > max_models:
        raise ValueError(f"Requested {len(origins)} CREATE MODEL runs, cap is {max_models}")

    bt_table = f"{project}.{LAB_DATASET}.arima_plus_backtest"
    t_start = time.time()
    for i, orig in enumerate(origins):
        origin_date = f"{orig}-01"
        origin_tag = str(orig).replace("-", "")
        q_train = render_sql("arima_plus_train.sql", project=project, lab_dataset=LAB_DATASET,
                             origin_date=origin_date, origin_tag=origin_tag)
        jt = client.query(q_train)
        jt.result()
        bytes_billed += int(jt.total_bytes_billed or 0)

        q_fc = render_sql("arima_plus_forecast.sql", project=project, lab_dataset=LAB_DATASET,
                          origin_date=origin_date, origin_tag=origin_tag)
        mode = "CREATE OR REPLACE TABLE" if i == 0 else "INSERT INTO"
        q_save = f"{mode} `{bt_table}` AS\n{q_fc}" if i == 0 else f"INSERT INTO `{bt_table}`\n{q_fc}"
        jf = client.query(q_save)
        jf.result()
        bytes_billed += int(jf.total_bytes_billed or 0)
        print(f"Origin {i + 1:2d}/{len(origins)} ({orig}) done in {time.time() - t_start:.1f}s", flush=True)

    # Export full backtest table locally without printing test-split metrics
    df = client.query(
        f"SELECT FORMAT_DATE('%Y-%m', origin_month) AS origin, geo, naics_code, store_type, "
        f"FORMAT_DATE('%Y-%m', target_month) AS month, step, pred_millions, low_millions, "
        f"high_millions, actual_millions, baseline_millions, ape, baseline_ape "
        f"FROM `{bt_table}` ORDER BY origin, geo, naics_code, step"
    ).to_dataframe(create_bqstorage_client=False)

    out_dir = HERE / "out"
    out_dir.mkdir(exist_ok=True)
    out_csv = out_dir / "arima_plus_backtest.csv"
    df.to_csv(out_csv, index=False)

    REPORTS.mkdir(exist_ok=True)

    meta = {
        "source_table": f"{SOURCE_DATASET}.retail_monthly",
        "lab_dataset": LAB_DATASET,
        "backtest_table": f"{LAB_DATASET}.arima_plus_backtest",
        "create_model_runs": len(origins),
        "series_count": n_series,
        "origins": [str(o) for o in origins],
        "rows_written": int(len(df)),
        "total_bytes_billed": bytes_billed,
        "total_mb_billed": round(bytes_billed / 1e6, 1),
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    (REPORTS / "arima_plus_run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Finished {len(origins)} models, {len(df)} forecast rows written to {out_csv} "
          f"({meta['total_mb_billed']} MB billed).")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    a = ap.parse_args()
    run_backtest(a.project)

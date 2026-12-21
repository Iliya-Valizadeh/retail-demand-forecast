"""Monthly retail forecast on Google Cloud, as an Airflow DAG.

StatCan table 20-10-0056 -> BigQuery raw table -> retail_monthly mart -> parity check
-> forecasts table. Each task calls a function in gcp/bq_pipeline.py.

Set FORECAST_GCP_PROJECT to a Google Cloud project to write to BigQuery. Leave it unset
for a dry run: the DAG then reads the CSV in the repo and writes files to gcp/out. CI runs
the dry run with dag.test().

StatCan publishes retail sales about 50 days after the month ends, usually near the 20th.
The DAG runs on the 22nd at 14:00 UTC. If the table fails a validation rule the first
task fails, and nothing downstream changes.
"""

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

try:
    from airflow.sdk import dag, task
except ImportError:  # Airflow 2
    from airflow.decorators import dag, task

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "gcp"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _project():
    return os.environ.get("FORECAST_GCP_PROJECT") or None


@dag(
    dag_id="retail_forecast_monthly",
    schedule="0 14 22 * *",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=10)},
    tags=["forecast", "bigquery", "statcan"],
)
def retail_forecast_monthly():
    @task
    def fetch_and_validate() -> str:
        """Download the table, check it against the copy in the repo, save it."""
        import bq_pipeline
        if _project() is None:
            return str(bq_pipeline.RAW_CSV)
        import tempfile

        import pandas as pd
        import statcan
        table = statcan.download_table()
        old = pd.read_csv(bq_pipeline.RAW_CSV, encoding="utf-8-sig")
        problems = statcan.validate_table(table, previous=old)
        if problems:
            raise ValueError("validation failed: " + "; ".join(problems[:5]))
        path = Path(tempfile.gettempdir()) / "statcan_20100056.csv"
        table.to_csv(path, index=False, encoding="utf-8-sig")
        return str(path)

    @task
    def load_raw(path: str) -> int:
        import bq_pipeline
        return bq_pipeline.load_raw(_project(), path)

    @task
    def build_mart(raw_rows: int) -> int:
        import bq_pipeline
        return bq_pipeline.build_mart(_project())

    @task
    def check_parity(mart_rows: int, path: str) -> dict:
        import bq_pipeline
        return bq_pipeline.check_parity(_project(), path=path)

    @task
    def publish_forecast(parity: dict) -> dict:
        import bq_pipeline
        return bq_pipeline.publish_forecast(_project())

    path = fetch_and_validate()
    parity = check_parity(build_mart(load_raw(path)), path)
    publish_forecast(parity)


dag_obj = retail_forecast_monthly()

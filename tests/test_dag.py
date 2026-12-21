"""The Airflow DAG. Skips where Airflow is not installed (it does not run on Windows).

CI installs Airflow in its own job and runs the whole DAG with dag.test() in dry-run
mode, so every task really executes, in order, under Airflow.
"""

import importlib
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("airflow")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gcp" / "dags"))


@pytest.fixture(scope="module")
def dag():
    os.environ.pop("FORECAST_GCP_PROJECT", None)
    return importlib.import_module("retail_forecast_dag").dag_obj


def test_tasks_and_order(dag):
    assert set(dag.task_ids) == {"fetch_and_validate", "load_raw", "build_mart",
                                 "check_parity", "publish_forecast"}
    up = {t.task_id: set(t.upstream_task_ids) for t in dag.tasks}
    assert up["load_raw"] == {"fetch_and_validate"}
    assert up["build_mart"] == {"load_raw"}
    assert up["check_parity"] == {"build_mart", "fetch_and_validate"}
    assert up["publish_forecast"] == {"check_parity"}


def test_full_dry_run(dag):
    run = dag.test()
    assert str(run.state).endswith("success")

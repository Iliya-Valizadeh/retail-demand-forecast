"""The BigQuery pipeline in dry-run mode: same numbers as the pandas pipeline."""

import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gcp"))
sys.path.insert(0, str(ROOT))

import bq_pipeline  # noqa: E402


@pytest.fixture(scope="module")
def mart():
    bq_pipeline.load_raw(None)
    bq_pipeline.build_mart(None)
    return pd.read_csv(bq_pipeline.OUT / "retail_monthly.csv", dtype={"naics_code": str})


def test_raw_keeps_every_row():
    raw = pd.read_csv(bq_pipeline.RAW_CSV, encoding="utf-8-sig")
    assert len(bq_pipeline.clean_raw()) == len(raw)


def test_mart_has_one_row_per_month_place_and_store_type(mart):
    assert mart.naics_code.notna().all()
    assert not mart.duplicated(["ref_month", "geo", "naics_code"]).any()
    assert (mart.sales_millions > 0).all()
    assert mart.naics_code.nunique() == 30


def test_mart_matches_pandas_pipeline(mart):
    out = bq_pipeline.check_parity(None)
    for geo, r in out.items():
        assert r["months_missing_either_side"] == 0, geo
        assert r["max_abs_diff_millions"] == 0.0, geo


def _select_body(sql):
    body = sql[sql.upper().index("SELECT"):]
    body = re.sub(r"`[^`]+statcan_20100056`|\$\{ref\(\"statcan_20100056\"\)\}", "RAW", body)
    return " ".join(body.replace(";", "").split())


def test_dataform_and_sql_use_the_same_query():
    sql = (ROOT / "gcp/sql/retail_monthly.sql").read_text(encoding="utf-8")
    sqlx = (ROOT / "gcp/dataform/definitions/retail_monthly.sqlx").read_text(encoding="utf-8")
    sqlx = sqlx[sqlx.index("}\n\n") + 3:]  # drop the config block
    assert _select_body(sql) == _select_body(sqlx)

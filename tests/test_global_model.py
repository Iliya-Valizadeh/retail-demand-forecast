"""Tests for the global gradient boosting model, statistical helpers, and BigQuery ML SQL."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "gcp"))

import bq_arima  # noqa: E402
import forecast as fc  # noqa: E402
import global_model as gm  # noqa: E402


def test_training_and_prediction_never_leak_future_months():
    panel_a = gm.load_panel_all()
    panel_b = gm.load_panel_all()
    cut_idx = panel_a["periods"].get_loc(pd.Period("2025-04", "M"))

    # Corrupt all data strictly after cut_idx in panel_b
    for k in ("y_arr", "log_y", "yoy", "yoy_m3", "yoy_m6", "yoy_m12"):
        panel_b[k] = panel_b[k].copy()
    panel_b["y_arr"][cut_idx + 1:, :] *= 3.5
    panel_b["log_y"][cut_idx + 1:, :] = np.log(panel_b["y_arr"][cut_idx + 1:, :])
    panel_b["yoy"][cut_idx + 1:, :] = 9.9
    panel_b["yoy_m3"][cut_idx + 1:, :] = 9.9
    panel_b["yoy_m6"][cut_idx + 1:, :] = 9.9
    panel_b["yoy_m12"][cut_idx + 1:, :] = 9.9

    Xa, ya = gm.build_training_data(panel_a, cut_idx)
    Xb, yb = gm.build_training_data(panel_b, cut_idx)
    assert np.array_equal(Xa, Xb, equal_nan=True)
    assert np.array_equal(ya, yb)

    can444 = panel_a["cols"].index(("Canada", "444"))
    fa = gm._feature_block(panel_a, cut_idx, 3, np.array([can444]))
    fb = gm._feature_block(panel_b, cut_idx, 3, np.array([can444]))
    assert np.array_equal(fa, fb, equal_nan=True)


def test_covid_target_exclusion_removes_shock_rows():
    panel = gm.load_panel_all()
    cut_idx = panel["periods"].get_loc(pd.Period("2024-05", "M"))
    X_ex, _ = gm.build_training_data(panel, cut_idx, exclude_covid=True)
    X_all, _ = gm.build_training_data(panel, cut_idx, exclude_covid=False)
    assert len(X_ex) < len(X_all)


def test_block_bootstrap_and_paired_summary():
    rng = np.random.default_rng(7)
    naive = np.full(24, 0.05) + rng.normal(0, 0.002, 24)
    better = naive - 0.015
    s = gm.paired_summary(better, naive, block_len=6, max_lag=5)
    assert s["ci95_pct"][0] <= s["mape_pct"] <= s["ci95_pct"][1]
    assert s["diff_vs_naive_pp"] < 0
    assert s["diff_ci95_pp"][1] < 0
    assert s["dm_p_value"] < 0.05
    assert s["origins_beating_naive"] == 24


def test_interval_is_centred_when_first_and_last_scores_are_large():
    scores = np.array([9.0, 8.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 8.0, 9.0])
    lo, hi = gm.block_bootstrap_ci(scores, block_len=6)
    mean = scores.mean()
    assert lo < mean < hi
    assert abs((lo + hi) / 2 - mean) < 0.35 * (hi - lo)


def test_choose_ensemble_weights_picks_exact_model():
    act = np.array([100.0, 120.0, 90.0, 110.0])
    preds = {
        "exact": act.copy(),
        "high1": act * 1.15,
        "high2": act * 1.25,
    }
    w, mape = gm.choose_ensemble_weights(preds, act, step=0.05)
    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert w["exact"] == 1.0
    assert mape == 0.0


def test_arima_sql_templates_only_write_to_retail_lab():
    for name in ("arima_plus_full_history.sql", "arima_plus_train.sql", "arima_plus_forecast.sql"):
        sql = (ROOT / "gcp/sql" / name).read_text(encoding="utf-8")
        assert "{source_dataset}" not in sql or "CREATE OR REPLACE TABLE `{project}.{lab_dataset}." in sql
        assert "DROP TABLE" not in sql.upper()
        assert "DELETE FROM" not in sql.upper()
        assert "{lab_dataset}" in sql


def test_arima_backtest_origins_match_forecast_py():
    s, _ = fc.ingest("Canada", "444")
    b = fc.backtest(s, {"Same month last year": fc.seasonal_naive})
    expected = sorted(b.origin.unique())
    actual = [str(p) for p in bq_arima.backtest_origins(str(s.index[-1]))]
    assert actual == expected
    assert len(actual) == 24 <= 30

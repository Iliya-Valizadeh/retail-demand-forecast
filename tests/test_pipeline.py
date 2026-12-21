import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import forecast  # noqa: E402


def test_data_is_complete():
    s, checks = forecast.ingest("Canada")
    assert checks["missing_months"] == 0
    assert checks["bad_rows_set_aside"] == 0
    assert (s > 0).all()


def test_same_month_last_year_repeats_the_year():
    s, _ = forecast.ingest("Canada")
    pred = forecast.seasonal_naive(s, 6)
    assert list(pred) == list(s.iloc[-12:-6])


def test_backtest_only_scores_unseen_months():
    s, _ = forecast.ingest("Canada")
    b = forecast.backtest(s)
    assert b.origin.nunique() == forecast.N_ORIGINS
    assert (b.step.between(1, forecast.HORIZON)).all()


def test_keras_model_returns_positive_forecast():
    import pytest
    pytest.importorskip("tensorflow")
    s, _ = forecast.ingest("Canada")
    pred = forecast.keras_net(s.iloc[:-6], 6)
    assert len(pred) == 6
    assert (pred > 0).all()


def test_keras_lstm_returns_positive_forecast():
    import pytest
    pytest.importorskip("tensorflow")
    s, _ = forecast.ingest("Canada")
    pred = forecast.keras_lstm(s.iloc[:-6], 6)
    assert len(pred) == 6
    assert (pred > 0).all()


def test_seasonal_index_averages_one():
    s, _ = forecast.ingest("Canada")
    idx = forecast.seasonal_index(s)
    assert len(idx) == 12 and abs(idx.mean() - 1) < 1e-9
    assert idx.idxmax() == 5  # May is the peak


def test_range_coverage_counts_forecasts_inside_the_width():
    import pandas as pd
    b = pd.DataFrame({"origin": ["a", "a", "b", "b"], "step": [1, 2, 1, 2],
                      "actual": [100.0] * 4, "pred": [101.0, 106.0, 99.0, 90.0]})
    c = forecast.range_coverage(b, 0.05)
    assert c["coverage"] == 0.5 and c["forecasts"] == 4

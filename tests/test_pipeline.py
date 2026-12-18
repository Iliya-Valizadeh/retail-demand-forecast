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

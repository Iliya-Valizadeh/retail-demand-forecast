"""The check on series that don't overlap, and the numbers the README takes from it."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import global_model as gm  # noqa: E402
import leaf_series as ls  # noqa: E402

RESULTS = json.loads((ROOT / "results_leaf_series.json").read_text(encoding="utf-8"))
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_only_the_smallest_pieces_are_kept():
    keys = [("Canada", "444"), ("Ontario", "44-45"), ("Ontario", "441"), ("Ontario", "4411"),
            ("Ontario", "44111"), ("Ontario", "444"), ("Quebec", "441"), ("Toronto, Ontario", "444")]
    assert ls.leaves(keys) == [("Ontario", "44111"), ("Ontario", "444"), ("Quebec", "441")]


def test_kept_series_never_hold_each_other():
    panel = gm.load_panel_all()
    keep = ls.leaves([key for key, full in zip(panel["cols"], panel["full_mask"], strict=True) if full])
    assert len(keep) == RESULTS["One shared model"]["series"]
    for geo, code in keep:
        assert not any(g == geo and c != code and c.startswith(code) for g, c in keep)


def test_dollar_miss_by_hand():
    t = pd.DataFrame({"actual": [100.0, 10.0], "pred": [90.0, 20.0], "baseline": [100.0, 10.0]})
    s = ls.scores(t)
    assert s["average_miss"] == pytest.approx(55.0)
    assert s["dollar_miss"] == pytest.approx(100 * 20 / 110)
    assert s["simple_dollar_miss"] == 0


def test_readme_numbers():
    for name, label in (("BigQuery ML ARIMA_PLUS", "BigQuery ML ARIMA_PLUS"), ("One shared model", "One shared model")):
        r = RESULTS[name]
        row = (f"| {label} | {r['average_miss']:.2f}% | ${r['dollar_miss']:.2f} "
               f"| {r['series_ahead']} of {r['series']} |")
        assert row in README
    r = RESULTS["One shared model"]
    assert f"| Same month last year | {r['simple_average_miss']:.2f}% | ${r['simple_dollar_miss']:.2f} | |" in README
    low, high = r["ranges"]["dollar_gain"]
    assert f"saves {r['dollar_gain']:.2f} missed dollars per $100 sold (95% interval {low:.2f} to {high:.2f})" in README

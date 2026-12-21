import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import live_check  # noqa: E402
import refresh  # noqa: E402

PUB = {"forecasts": [{"data_through": "2026-09", "range_pct": 5.0,
                      "forecast_millions": {"2026-10": 4000.0, "2026-11": 3000.0}}]}


def actual(**kw):
    return pd.Series(kw.values(), index=pd.PeriodIndex([k.replace("_", "-") for k in kw], freq="M"), dtype=float)


def test_nothing_scored_when_no_new_month():
    assert live_check.score(PUB, actual(**{"2026_09": 3900})) == []


def test_miss_and_range_for_a_new_month():
    rows = live_check.score(PUB, actual(**{"2026_09": 3900, "2026_10": 4100}))
    assert len(rows) == 1
    r = rows[0]
    assert r["month"] == "2026-10" and r["miss_pct"] == round((4000 - 4100) / 4100 * 100, 2)
    assert r["inside_range"] is True


def test_outside_range_is_reported():
    rows = live_check.score(PUB, actual(**{"2026_10": 4400}))
    assert rows[0]["inside_range"] is False


def test_months_already_in_the_training_data_are_not_scored():
    pub = {"forecasts": [{"data_through": "2026-10", "range_pct": 5.0,
                          "forecast_millions": {"2026-10": 4000.0, "2026-11": 3000.0}}]}
    rows = live_check.score(pub, actual(**{"2026_10": 4100, "2026_11": 3050}))
    assert [r["month"] for r in rows] == ["2026-11"]


def test_published_file_is_well_formed():
    pub = json.loads((live_check.HERE / "published_forecasts.json").read_text())
    for v in pub["forecasts"]:
        assert v["range_pct"] > 0 and len(v["forecast_millions"]) == 6


def test_readme_block_has_both_markers():
    text = (live_check.HERE / "README.md").read_text(encoding="utf-8")
    assert refresh.START in text and refresh.END in text
    block = refresh.live_block({"scored": [], "latest_month_published": "2026-09"})
    assert "No month covered" in block

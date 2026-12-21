import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import statcan  # noqa: E402


def make(values, start="2024-01"):
    idx = pd.period_range(start, periods=len(values), freq="M")
    return pd.Series(values, index=idx, dtype=float)


def test_clean_series_passes():
    assert statcan.check_series(make([100, 110, 120, 115])) == []


def test_gap_is_caught():
    s = make([100, 110, 120, 115, 130]).drop(pd.Period("2024-03", "M"))
    assert any("missing months" in p for p in statcan.check_series(s))


def test_negative_and_zero_sales_are_caught():
    assert any("zero or negative" in p for p in statcan.check_series(make([100, -5, 120])))
    assert any("zero or negative" in p for p in statcan.check_series(make([100, 0, 120])))


def test_empty_value_is_caught():
    assert any("empty" in p for p in statcan.check_series(make([100, float("nan"), 120])))


def test_repeated_month_is_caught():
    s = make([100, 110, 120])
    s = pd.concat([s, s.iloc[:1]])
    assert any("repeated" in p for p in statcan.check_series(s))


def test_month_over_month_jump_bounds():
    assert any("jump" in p for p in statcan.check_series(make([100, 30, 40])))    # -70%
    assert any("jump" in p for p in statcan.check_series(make([100, 300, 310])))  # +200%
    assert statcan.check_series(make([100, 190, 100])) == []                      # +90%, -47%: allowed


def rows(geo, values, start="2024-01"):
    return pd.DataFrame({
        "REF_DATE": [str(p) for p in pd.period_range(start, periods=len(values), freq="M")],
        "GEO": geo, statcan.NAICS_COL: "Building material and garden equipment and supplies dealers [444]",
        "Adjustments": "Unadjusted", "VALUE": values, "STATUS": "A"})


def test_missing_column_is_a_schema_error():
    t = rows("Canada", [1000, 1100]).drop(columns=["STATUS"])
    assert statcan.validate_table(t, geos=("Canada",))[0].startswith("schema")


def test_validate_table_passes_and_flags_big_revision():
    old = rows("Canada", [1000, 1100, 1200])
    new = rows("Canada", [1000, 1100, 1200, 1250])
    assert statcan.validate_table(new, previous=old, geos=("Canada",)) == []
    revised = rows("Canada", [1000, 1300, 1200, 1250])
    assert any("revised" in p for p in statcan.validate_table(revised, previous=old, geos=("Canada",)))


def test_repo_data_passes_every_rule():
    t = pd.read_csv(Path(__file__).resolve().parent.parent / "raw_statcan_20100056.csv", encoding="utf-8-sig")
    assert statcan.validate_table(t) == []

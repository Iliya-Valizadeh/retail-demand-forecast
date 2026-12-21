"""Score published multi-series forecasts once Statistics Canada releases new months.

Reads published_all_series.csv (append-only) and compares each forecast whose month is
now in the Statistics Canada table against both the actual sales and the same-month-last-
year baseline. Never scores a row whose month is at or before data_through, or whose
published_on date is on or after the release date of that month.

Run: python score_all_series.py
     python score_all_series.py --csv raw_statcan_20100056.csv
"""
import argparse
import datetime
import json
from pathlib import Path

import pandas as pd

import statcan

HERE = Path(__file__).parent
RAW_CSV = HERE / "raw_statcan_20100056.csv"
PUBLISHED_CSV = HERE / "published_all_series.csv"
SCORES_JSON = HERE / "live_scores.json"

# Known exact Statistics Canada release dates for monthly retail trade (Table 20-10-0056).
KNOWN_RELEASE_DATES = {
    "2026-10": "2026-12-18",
}


def release_cutoff_date(month_str, release_dates=None):
    """Return the earliest release date for a reference month (YYYY-MM).

    Uses an explicit release date if provided or known; otherwise uses the 1st day of
    month + 2 (Statistics Canada publishes retail sales ~7 weeks after month end).
    """
    if release_dates and month_str in release_dates:
        val = release_dates[month_str]
        return val if isinstance(val, datetime.date) else datetime.date.fromisoformat(str(val))
    if month_str in KNOWN_RELEASE_DATES:
        return datetime.date.fromisoformat(KNOWN_RELEASE_DATES[month_str])
    p = pd.Period(month_str, freq="M") + 2
    return datetime.date(p.year, p.month, 1)


def extract_actuals(table):
    """Extract positive unadjusted total retail sales in millions keyed by (geo, code, YYYY-MM)."""
    d = table[
        (table["Adjustments"] == "Unadjusted")
        & (table["Sales"] == "Total retail sales")
        & (table["VALUE"] > 0)
    ].copy()
    d["naics_code"] = d[statcan.NAICS_COL].str.extract(r"\[([0-9A-Z-]+)\]$")
    d["month"] = pd.to_datetime(d["REF_DATE"]).dt.strftime("%Y-%m")
    d["sales_millions"] = d["VALUE"] / 1000.0
    latest = str(d["month"].max()) if len(d) else None
    actuals = {
        (row.GEO, str(row.naics_code), row.month): float(row.sales_millions)
        for row in d[["GEO", "naics_code", "month", "sales_millions"]].itertuples(index=False)
    }
    return actuals, latest


def score_published(published_df, actuals, latest_month=None, release_dates=None):
    """Score all eligible published rows against actuals and the baseline forecast."""
    n_published = int(len(published_df))
    n_series = int(published_df[["geo", "naics_code"]].drop_duplicates().shape[0]) if n_published else 0
    n_vintages = int(published_df["data_through"].nunique()) if n_published else 0

    apes = []
    base_apes = []
    beats = 0
    inside = 0
    skipped_late = 0

    for row in published_df.itertuples(index=False):
        month_p = pd.Period(str(row.month), freq="M")
        through_p = pd.Period(str(row.data_through), freq="M")
        if month_p <= through_p:
            continue
        key = (str(row.geo), str(row.naics_code), str(row.month))
        if key not in actuals:
            continue

        pub_date = datetime.date.fromisoformat(str(row.published_on))
        cutoff = release_cutoff_date(str(row.month), release_dates=release_dates)
        if pub_date >= cutoff:
            skipped_late += 1
            continue

        actual = actuals[key]
        pred = float(row.forecast_millions)
        base = float(row.baseline_forecast_millions)
        lo = float(row.low_millions)
        hi = float(row.high_millions)

        err = abs(pred - actual)
        base_err = abs(base - actual)
        apes.append(err / actual)
        base_apes.append(base_err / actual)
        if err < base_err:
            beats += 1
        if lo <= actual <= hi:
            inside += 1

    n_scored = len(apes)
    return {
        "latest_month_published": latest_month,
        "series_published": n_series,
        "vintages_published": n_vintages,
        "forecasts_published": n_published,
        "forecasts_scored": n_scored,
        "average_miss_pct": round(sum(apes) / n_scored * 100.0, 2) if n_scored else None,
        "baseline_average_miss_pct": round(sum(base_apes) / n_scored * 100.0, 2) if n_scored else None,
        "share_beating_baseline": round(beats / n_scored, 4) if n_scored else None,
        "share_inside_range": round(inside / n_scored, 4) if n_scored else None,
        "skipped_published_after_release": skipped_late,
    }


def build(table, published_path=PUBLISHED_CSV, release_dates=None):
    """Score published_all_series.csv using a loaded Statistics Canada DataFrame."""
    pub_df = pd.read_csv(published_path, dtype={"naics_code": str})
    actuals, latest = extract_actuals(table)
    return score_published(pub_df, actuals, latest_month=latest, release_dates=release_dates)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(RAW_CSV), help="Statistics Canada CSV on disk")
    ap.add_argument("--published", default=str(PUBLISHED_CSV))
    ap.add_argument("--out", default=str(SCORES_JSON))
    a = ap.parse_args()
    table = pd.read_csv(a.csv, encoding="utf-8-sig")
    out = build(table, published_path=Path(a.published))
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

"""Score forecasts that were published before their months existed.

`published_forecasts.json` holds each forecast exactly as it was published, with the last
month of data it saw and the range it stated. When Statistics Canada publishes a month
that a forecast covers, this script compares the two. Nothing is refitted, so the result
is a true out-of-sample test.

Run: python live_check.py            (downloads the newest table)
     python live_check.py --csv FILE (uses a table already on disk)
"""
import argparse
import json
from pathlib import Path

import pandas as pd

import statcan

HERE = Path(__file__).parent


def score(published, actual):
    """Compare each published forecast with the months that are now out.

    `actual` is the Canada series in millions. Returns one row per scored month.
    """
    rows = []
    for v in published["forecasts"]:
        pct = v["range_pct"] / 100.0
        for month, pred in v["forecast_millions"].items():
            p = pd.Period(month, "M")
            if p <= pd.Period(v["data_through"], "M") or p not in actual.index:
                continue
            a = float(actual[p])
            rows.append({
                "forecast_made_with_data_through": v["data_through"], "month": month,
                "forecast_millions": pred, "actual_millions": round(a, 1),
                "miss_pct": round((pred - a) / a * 100, 2),
                "range_low": round(pred * (1 - pct), 1), "range_high": round(pred * (1 + pct), 1),
                "inside_range": bool(pred * (1 - pct) <= a <= pred * (1 + pct)),
            })
    return rows


def build(table):
    published = json.loads((HERE / "published_forecasts.json").read_text())
    actual = statcan.series(table, "Canada")
    rows = score(published, actual)
    return {
        "latest_month_published": str(actual.index.max()),
        "months_scored": len(rows),
        "mean_abs_miss_pct": round(sum(abs(r["miss_pct"]) for r in rows) / len(rows), 2) if rows else None,
        "inside_range": sum(r["inside_range"] for r in rows),
        "scored": rows,
        "problems_in_downloaded_table": statcan.validate_table(table),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="use this table instead of downloading")
    a = ap.parse_args()
    table = pd.read_csv(a.csv, encoding="utf-8-sig") if a.csv else statcan.download_table()
    out = build(table)
    (HERE / "live_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "scored"}, indent=1))
    for r in out["scored"]:
        print(r["month"], r["forecast_millions"], r["actual_millions"], f'{r["miss_pct"]:+.2f}%',
              "inside" if r["inside_range"] else "OUTSIDE")
    if not out["scored"]:
        print("No month covered by a published forecast is out yet.")


if __name__ == "__main__":
    main()

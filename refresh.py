"""Monthly refresh: download, check, refit, re-score, and rewrite the live-check block.

Stops with a non-zero exit code if the new table fails a validation rule, so the scheduled
workflow opens no pull request on bad data. Exits quietly when no new month is out.
Run: python refresh.py            (or --csv FILE to use a table already on disk)
"""
import argparse
import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

import live_check
import publish_all_series
import score_all_series
import statcan

HERE = Path(__file__).parent
RAW = HERE / "raw_statcan_20100056.csv"
START, END = "<!-- live-check:start -->", "<!-- live-check:end -->"


def live_block(lc):
    """Markdown for the live-check section of the README, from live_check.json."""
    lines = [START]
    if not lc["scored"]:
        lines.append("No month covered by the published forecast is out yet. "
                     f"The newest month is {lc['latest_month_published']}.")
    else:
        lines += ["| Month | Forecast | Published | Miss | Inside range |", "|---|---|---|---|---|"]
        for r in lc["scored"]:
            lines.append(f"| {r['month']} | ${r['forecast_millions']:,.0f} million | "
                         f"${r['actual_millions']:,.1f} million | {r['miss_pct']:+.1f}% | "
                         f"{'yes' if r['inside_range'] else 'no'} ({r['range_low']:,.0f} to {r['range_high']:,.0f}) |")
    lines.append(END)
    return "\n".join(lines)


def rewrite_readme(lc):
    p = HERE / "README.md"
    text = p.read_text(encoding="utf-8")
    if START in text:
        text = re.sub(f"{re.escape(START)}.*?{re.escape(END)}", lambda m: live_block(lc), text, flags=re.S)
        p.write_text(text, encoding="utf-8")


def add_vintage(results):
    p = HERE / "published_forecasts.json"
    pub = json.loads(p.read_text())
    through = results["checks"]["last"]
    if any(v["data_through"] == through for v in pub["forecasts"]):
        return
    pub["forecasts"].append({"published": datetime.date.today().isoformat(), "data_through": through,
                             "method": results["best_model"],
                             "range_pct": results["within_pct_8_in_10_months"],
                             "forecast_millions": results["forecast_millions"]})
    p.write_text(json.dumps(pub, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    a = ap.parse_args()
    table = pd.read_csv(a.csv, encoding="utf-8-sig") if a.csv else statcan.download_table()
    old = pd.read_csv(RAW, encoding="utf-8-sig")
    problems = statcan.validate_table(table, previous=old)
    if problems:
        print("Validation failed:\n- " + "\n- ".join(problems))
        sys.exit(1)
    new_last = statcan.series(table, "Canada").index.max()
    old_last = statcan.series(old, "Canada").index.max()
    # score first, with the table in hand, so the result does not depend on refit success
    lc = live_check.build(table)
    (HERE / "live_check.json").write_text(json.dumps(lc, indent=2))
    ls = score_all_series.build(table)
    (HERE / "live_scores.json").write_text(json.dumps(ls, indent=2) + "\n", encoding="utf-8")
    rewrite_readme(lc)
    if new_last <= old_last:
        print(f"No new month. Newest is {new_last}. Live check refreshed.")
        return
    table.to_csv(RAW, index=False, encoding="utf-8-sig")
    for script in ("forecast.py", "hierarchy.py"):
        subprocess.run([sys.executable, str(HERE / script)], check=True, cwd=HERE,
                       stdout=subprocess.DEVNULL)
    add_vintage(json.loads((HERE / "results.json").read_text()))
    publish_all_series.publish(raw_csv=RAW)
    ls = score_all_series.build(table)
    (HERE / "live_scores.json").write_text(json.dumps(ls, indent=2) + "\n", encoding="utf-8")
    print(f"Refreshed through {new_last}. Months scored: {lc['months_scored']}, "
          f"inside range: {lc['inside_range']}. All-series scored: {ls['forecasts_scored']}.")


if __name__ == "__main__":
    main()

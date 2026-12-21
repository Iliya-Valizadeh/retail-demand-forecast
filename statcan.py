"""Download and check the Statistics Canada table used by this project.

Table 20-10-0056-01 (product id 20100056), monthly retail trade sales by industry.
The download address comes from the official web data service (WDS).
"""
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
PRODUCT_ID = "20100056"
WDS_URL = f"https://www150.statcan.gc.ca/t1/wds/rest/getFullTableDownloadCSV/{PRODUCT_ID}/en"
NAICS_COL = "North American Industry Classification System (NAICS)"
REQUIRED_COLUMNS = ["REF_DATE", "GEO", NAICS_COL, "Adjustments", "VALUE", "STATUS"]
# One month can fall by at most 60% or rise by at most 150% before a series is rejected.
# The largest real moves in the nine bottom series are -40% and +102% (Quebec).
MOM_BOUNDS = (-0.60, 1.50)
# A month already in the repo may be revised by Statistics Canada. More than this is suspect.
MAX_REVISION = 0.05
PROVINCES = ["Prince Edward Island", "Nova Scotia", "New Brunswick", "Quebec", "Ontario",
             "Manitoba", "Alberta", "British Columbia"]


def _open(url, timeout):
    # the server answers 403 to the default Python client name
    req = urllib.request.Request(url, headers={"User-Agent": "retail-demand-forecast/1.0"})
    return urllib.request.urlopen(req, timeout=timeout)


def download_table():
    """Return the full table as a DataFrame, straight from the web data service."""
    with _open(WDS_URL, 60) as r:
        reply = json.load(r)
    if reply.get("status") != "SUCCESS":
        raise RuntimeError(f"web data service said {reply!r}")
    with _open(reply["object"], 300) as r:
        blob = r.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        return pd.read_csv(z.open(f"{PRODUCT_ID}.csv"), encoding="utf-8-sig")


def series(table, geo, code="444"):
    """Monthly unadjusted sales in millions of dollars for one region and industry."""
    d = table[(table.GEO == geo) & table[NAICS_COL].str.contains(f"[{code}]", regex=False)
              & (table.Adjustments == "Unadjusted")]
    s = d.set_index(pd.to_datetime(d.REF_DATE)).VALUE.sort_index() / 1000.0
    s.index = s.index.to_period("M")
    return s


def validate_table(table, previous=None, geos=("Canada", *PROVINCES), code="444"):
    """Return a list of problems. An empty list means the table passed every rule."""
    problems = []
    missing = [c for c in REQUIRED_COLUMNS if c not in table.columns]
    if missing:
        return [f"schema: missing columns {missing}"]
    for geo in geos:
        s = series(table, geo, code)
        if s.empty:
            problems.append(f"{geo}: no rows")
            continue
        problems += check_series(s, geo)
        if previous is not None:
            old = series(previous, geo, code)
            both = old.index.intersection(s.index)
            if len(both):
                rev = ((s[both] - old[both]).abs() / old[both]).max()
                if rev > MAX_REVISION:
                    problems.append(f"{geo}: an old month was revised by {rev:.1%}")
            if len(both) and s.index.max() < old.index.max():
                problems.append(f"{geo}: new data ends before the old data")
    return problems


def check_series(s, geo="series"):
    """Rules for one series: no repeats, no gaps, no empty or negative sales, bounded jumps."""
    problems = []
    if s.index.has_duplicates:
        problems.append(f"{geo}: repeated months")
    full = pd.period_range(s.index.min(), s.index.max(), freq="M")
    gaps = [str(p) for p in full.difference(s.index)]
    if gaps:
        problems.append(f"{geo}: missing months {gaps[:3]}")
    if s.isna().any():
        problems.append(f"{geo}: {int(s.isna().sum())} empty values")
    if (s.dropna() <= 0).any():
        problems.append(f"{geo}: zero or negative sales")
    mom = s.dropna().pct_change().dropna()
    lo, hi = MOM_BOUNDS
    jumps = mom[(mom < lo) | (mom > hi)]
    if len(jumps):
        problems.append(f"{geo}: month over month jump of {jumps.iloc[0]:+.0%} in {jumps.index[0]}")
    return problems

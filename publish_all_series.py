"""Publish 6-month forecasts for every full-history series to an append-only CSV.

Uses the global gradient boosting model that won the 350-series backtest (results_global.json).
Appends one new vintage per data_through month to published_all_series.csv and records the
SHA-256 hash of each vintage's rows in published_all_series.sha256.json so edits to old
rows are caught automatically.

Run: python publish_all_series.py
"""
import argparse
import csv
import datetime
import hashlib
import io
import json
from pathlib import Path

import numpy as np

import global_model as gm

HERE = Path(__file__).parent
RAW_CSV = HERE / "raw_statcan_20100056.csv"
PUBLISHED_CSV = HERE / "published_all_series.csv"
MANIFEST_JSON = HERE / "published_all_series.sha256.json"
WIDTHS_JSON = HERE / "series_range_widths.json"
METHOD_NAME = "Global gradient boosting"

COLUMNS = [
    "published_on",
    "data_through",
    "geo",
    "naics_code",
    "store_type",
    "month",
    "method",
    "forecast_millions",
    "low_millions",
    "high_millions",
    "baseline_forecast_millions",
]


def _serialize_rows(rows):
    """Serialize row dicts into deterministic LF-terminated CSV lines (no header)."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    for r in rows:
        writer.writerow(r)
    return [line for line in buf.getvalue().split("\n") if line]


def hash_lines(lines):
    """Return hex SHA-256 of normalized CSV lines joined by LF."""
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _group_csv_lines_by_vintage(csv_path):
    """Read raw data lines from published_all_series.csv grouped by (published_on, data_through)."""
    text = Path(csv_path).read_text(encoding="utf-8")
    raw_lines = [line for line in text.replace("\r\n", "\n").split("\n") if line]
    if not raw_lines:
        return [], {}
    header = next(csv.reader([raw_lines[0]]))
    if header != COLUMNS:
        raise ValueError(f"Unexpected header in {csv_path}: {header}")
    grouped = {}
    order = []
    for line in raw_lines[1:]:
        fields = next(csv.reader([line]))
        key = (fields[0], fields[1])
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(line)
    return order, grouped


def verify_published_hashes(csv_path=PUBLISHED_CSV, manifest_path=MANIFEST_JSON):
    """Verify every recorded vintage in published_all_series.csv matches its stored SHA-256.

    Raises ValueError if any previously published row was edited, reordered, or removed.
    """
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    _, grouped = _group_csv_lines_by_vintage(csv_path)
    for entry in manifest["vintages"]:
        key = (entry["published_on"], entry["data_through"])
        if key not in grouped:
            raise ValueError(f"Published vintage {key} is missing from {csv_path}")
        lines = grouped[key]
        if len(lines) != entry["rows"]:
            raise ValueError(
                f"Published vintage {key} row count changed: expected {entry['rows']}, got {len(lines)}"
            )
        actual_hash = hash_lines(lines)
        if actual_hash != entry["sha256"]:
            raise ValueError(
                f"Published vintage {key} was modified: hash mismatch "
                f"({actual_hash[:12]} != {entry['sha256'][:12]})"
            )
    return len(manifest["vintages"])


def _load_widths(widths_path):
    if Path(widths_path).exists():
        widths = json.loads(Path(widths_path).read_text(encoding="utf-8"))
        fallback = float(np.median(list(widths.values()))) if widths else 8.0
        return widths, fallback
    return {}, 8.0


def publish(
    raw_csv=RAW_CSV,
    out_csv=PUBLISHED_CSV,
    manifest_path=MANIFEST_JSON,
    widths_path=WIDTHS_JSON,
    published_on=None,
):
    """Append a new 6-month forecast vintage for all full-history series if not already published."""
    out_csv = Path(out_csv)
    manifest_path = Path(manifest_path)

    if out_csv.exists():
        if not manifest_path.exists():
            raise ValueError(f"Missing hash manifest {manifest_path} for existing {out_csv}")
        verify_published_hashes(out_csv, manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "note": "SHA-256 hashes of each frozen vintage in published_all_series.csv. Never edit old rows.",
            "vintages": [],
        }

    panel = gm.load_panel_all(raw_csv)
    data_through = str(panel["periods"][-1])

    if any(v["data_through"] == data_through for v in manifest["vintages"]):
        return {"added": False, "data_through": data_through, "rows_added": 0}

    pub_date = published_on or datetime.date.today().isoformat()
    widths, fallback_w = _load_widths(widths_path)
    fc_df = gm.forecast_next_all(panel, horizon=gm.HORIZON)
    fc_df = fc_df.sort_values(["geo", "naics_code", "month"]).reset_index(drop=True)

    rows = []
    for r in fc_df.itertuples(index=False):
        w_pct = widths.get(f"{r.geo}|{r.naics_code}", fallback_w) / 100.0
        pred = float(r.forecast_millions)
        base = float(r.baseline_forecast_millions)
        lo = max(0.0, pred * (1.0 - w_pct))
        hi = pred * (1.0 + w_pct)
        rows.append({
            "published_on": pub_date,
            "data_through": data_through,
            "geo": r.geo,
            "naics_code": str(r.naics_code),
            "store_type": r.store_type,
            "month": r.month,
            "method": METHOD_NAME,
            "forecast_millions": f"{pred:.2f}",
            "low_millions": f"{lo:.2f}",
            "high_millions": f"{hi:.2f}",
            "baseline_forecast_millions": f"{base:.2f}",
        })

    new_lines = _serialize_rows(rows)
    new_hash = hash_lines(new_lines)

    if not out_csv.exists():
        header_line = ",".join(COLUMNS) + "\n"
        out_csv.write_text(header_line + "\n".join(new_lines) + "\n", encoding="utf-8")
    else:
        with out_csv.open("a", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(new_lines) + "\n")

    manifest["vintages"].append({
        "published_on": pub_date,
        "data_through": data_through,
        "series": int(fc_df[["geo", "naics_code"]].drop_duplicates().shape[0]),
        "rows": len(new_lines),
        "sha256": new_hash,
    })
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    verify_published_hashes(out_csv, manifest_path)
    return {
        "added": True,
        "published_on": pub_date,
        "data_through": data_through,
        "series": int(fc_df[["geo", "naics_code"]].drop_duplicates().shape[0]),
        "rows_added": len(new_lines),
        "sha256": new_hash,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(RAW_CSV))
    ap.add_argument("--out", default=str(PUBLISHED_CSV))
    ap.add_argument("--manifest", default=str(MANIFEST_JSON))
    ap.add_argument("--published-on", default=None)
    a = ap.parse_args()
    info = publish(
        raw_csv=Path(a.csv),
        out_csv=Path(a.out),
        manifest_path=Path(a.manifest),
        published_on=a.published_on,
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

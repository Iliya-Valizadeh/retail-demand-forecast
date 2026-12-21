"""Tests for published_all_series.csv immutability, publishing, and live scoring."""

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import publish_all_series as pub  # noqa: E402
import score_all_series as sc  # noqa: E402


def test_published_all_series_hashes_are_intact():
    n = pub.verify_published_hashes(pub.PUBLISHED_CSV, pub.MANIFEST_JSON)
    assert n >= 1


def test_editing_an_old_row_fails_hash_verification(tmp_path):
    csv_copy = tmp_path / "published_all_series.csv"
    man_copy = tmp_path / "published_all_series.sha256.json"
    shutil.copy2(pub.PUBLISHED_CSV, csv_copy)
    shutil.copy2(pub.MANIFEST_JSON, man_copy)

    assert pub.verify_published_hashes(csv_copy, man_copy) >= 1

    # Tamper with one digit in the first data row
    lines = csv_copy.read_text(encoding="utf-8").splitlines()
    parts = lines[1].split(",")
    parts[7] = f"{float(parts[7]) + 1.0:.2f}"
    lines[1] = ",".join(parts)
    csv_copy.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="hash mismatch"):
        pub.verify_published_hashes(csv_copy, man_copy)


def test_published_all_series_schema_and_values():
    df = pd.read_csv(pub.PUBLISHED_CSV, dtype={"naics_code": str})
    assert list(df.columns) == pub.COLUMNS
    first = df[df["data_through"] == "2026-10"]
    assert len(first) == 2100
    assert (df.groupby("data_through").size() % 6 == 0).all()
    assert first[["geo", "naics_code"]].drop_duplicates().shape[0] == 350
    assert sorted(first["month"].unique()) == [
        "2026-11", "2026-12", "2027-01", "2027-02", "2027-03", "2027-04"
    ]
    assert (df["forecast_millions"] > 0).all()
    assert (df["baseline_forecast_millions"] > 0).all()
    assert (df["low_millions"] >= 0).all()
    assert (df["low_millions"] <= df["forecast_millions"]).all()
    assert (df["forecast_millions"] <= df["high_millions"]).all()


def test_publish_is_idempotent_for_existing_vintage(tmp_path):
    csv_copy = tmp_path / "published_all_series.csv"
    man_copy = tmp_path / "published_all_series.sha256.json"
    shutil.copy2(pub.PUBLISHED_CSV, csv_copy)
    shutil.copy2(pub.MANIFEST_JSON, man_copy)
    before = csv_copy.read_bytes()

    info = pub.publish(raw_csv=pub.RAW_CSV, out_csv=csv_copy, manifest_path=man_copy)
    assert info["added"] is False
    assert info["rows_added"] == 0
    assert csv_copy.read_bytes() == before


def test_score_all_series_reports_zero_scored_before_new_month():
    table = pd.read_csv(pub.RAW_CSV, encoding="utf-8-sig")
    out = sc.build(table, published_path=pub.PUBLISHED_CSV)
    saved = json.loads(sc.SCORES_JSON.read_text(encoding="utf-8"))
    assert out == saved
    assert out["forecasts_published"] == 2100
    assert out["series_published"] == 350
    assert out["forecasts_scored"] == 0
    assert out["average_miss_pct"] is None
    assert out["baseline_average_miss_pct"] is None
    assert out["share_beating_baseline"] is None
    assert out["share_inside_range"] is None


def test_score_all_series_scores_valid_rows_and_skips_post_release():
    pub_df = pd.DataFrame([
        # Valid: published before release (2027-01-22), beats baseline, inside range
        {
            "published_on": "2026-12-21", "data_through": "2026-10", "geo": "Canada",
            "naics_code": "444", "store_type": "Building [444]", "month": "2026-11",
            "method": "Global gradient boosting", "forecast_millions": 102.0,
            "low_millions": 95.0, "high_millions": 109.0, "baseline_forecast_millions": 110.0,
        },
        # Valid: published before release, worse than baseline, outside range
        {
            "published_on": "2026-12-21", "data_through": "2026-10", "geo": "Ontario",
            "naics_code": "444", "store_type": "Building [444]", "month": "2026-11",
            "method": "Global gradient boosting", "forecast_millions": 120.0,
            "low_millions": 110.0, "high_millions": 130.0, "baseline_forecast_millions": 105.0,
        },
        # Invalid: published ON the release date -> must be skipped
        {
            "published_on": "2027-01-22", "data_through": "2026-10", "geo": "Canada",
            "naics_code": "445", "store_type": "Food [445]", "month": "2026-11",
            "method": "Global gradient boosting", "forecast_millions": 100.0,
            "low_millions": 95.0, "high_millions": 105.0, "baseline_forecast_millions": 100.0,
        },
        # Invalid: published AFTER the release date -> must be skipped
        {
            "published_on": "2027-01-25", "data_through": "2026-10", "geo": "Canada",
            "naics_code": "441", "store_type": "Motor [441]", "month": "2026-11",
            "method": "Global gradient boosting", "forecast_millions": 100.0,
            "low_millions": 95.0, "high_millions": 105.0, "baseline_forecast_millions": 100.0,
        },
        # Invalid: month <= data_through -> must be skipped
        {
            "published_on": "2026-12-21", "data_through": "2026-11", "geo": "Canada",
            "naics_code": "444", "store_type": "Building [444]", "month": "2026-11",
            "method": "Global gradient boosting", "forecast_millions": 100.0,
            "low_millions": 95.0, "high_millions": 105.0, "baseline_forecast_millions": 100.0,
        },
    ])
    actuals = {
        ("Canada", "444", "2026-11"): 100.0,
        ("Ontario", "444", "2026-11"): 100.0,
        ("Canada", "445", "2026-11"): 100.0,
        ("Canada", "441", "2026-11"): 100.0,
    }
    res = sc.score_published(pub_df, actuals, latest_month="2026-11",
                             release_dates={"2026-11": "2027-01-22"})
    assert res["forecasts_published"] == 5
    assert res["forecasts_scored"] == 2
    assert res["skipped_published_after_release"] == 2
    # Row 1 ape = 2%, Row 2 ape = 20% -> mean = 11.0%
    assert res["average_miss_pct"] == 11.0
    # Baseline Row 1 ape = 10%, Row 2 ape = 5% -> mean = 7.5%
    assert res["baseline_average_miss_pct"] == 7.5
    assert res["share_beating_baseline"] == 0.5
    assert res["share_inside_range"] == 0.5

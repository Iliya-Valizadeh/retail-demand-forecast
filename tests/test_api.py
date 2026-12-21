import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402
import forecast  # noqa: E402

client = TestClient(api.app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_forecast_matches_the_script_and_has_a_range_for_canada():
    r = client.get("/forecast", params={"months": 6})
    assert r.status_code == 200
    body = r.json()
    s, _ = forecast.ingest("Canada", "444")
    expected = forecast.seasonal_naive(s, 6)
    assert [x["millions"] for x in body["forecast"]] == [round(float(v), 1) for v in expected]
    first = body["forecast"][0]
    assert first["low"] < first["millions"] < first["high"]
    assert body["data_ends"] == str(s.index[-1])
    assert body["forecast"][0]["month"] == str(s.index[-1] + 1)


def test_other_provinces_get_no_range():
    body = client.get("/forecast", params={"geo": "Ontario", "months": 3}).json()
    assert len(body["forecast"]) == 3
    assert "low" not in body["forecast"][0]
    assert body["range_note"].startswith("no range")


def test_bad_inputs_are_rejected():
    assert client.get("/forecast", params={"months": 13}).status_code == 422
    assert client.get("/forecast", params={"code": "44"}).status_code == 422
    assert client.get("/forecast", params={"geo": "Atlantis"}).status_code == 404


def test_geos_lists_canada_and_ontario():
    g = client.get("/geos").json()["geos"]
    assert "Canada" in g and "Ontario" in g

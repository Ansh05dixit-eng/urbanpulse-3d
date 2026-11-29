"""Phase 1 tests for src/ingest.py.

HOW THESE TESTS WORK (no internet needed)
-----------------------------------------
Real APIs are slow, rate-limited and occasionally down - never a good
dependency for a test suite. So we inject two fakes:

  * FakeResponse - pretends to be a requests.Response (status_code + .json())
  * FakeSession  - pretends to be a requests.Session; hands back queued replies

This is dependency injection: the production code accepts a ``session`` and a
``sleep`` argument, so tests can run in milliseconds and always agree.

One test is marked ``live`` and really hits Open-Meteo. It is skipped unless
you set URBANPULSE_LIVE=1, which keeps CI deterministic.

Run:
    python -m pytest                 # unit tests only
    URBANPULSE_LIVE=1 python -m pytest -m live   # also the real API
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

import pandas as pd
import pytest
import requests

from src import config, ingest

# --------------------------------------------------------------------------
# Test doubles
# --------------------------------------------------------------------------
HOURS = [f"2026-11-28T{hour:02d}:00" for hour in range(6)]


def _no_sleep(_seconds: float) -> None:
    """Stand-in for time.sleep so retry tests do not actually wait."""


class FakeResponse:
    """Minimal stand-in for requests.Response."""

    def __init__(self, status_code: int = 200, payload=None, text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("response body is not JSON")
        return self._payload


class FakeSession:
    """Returns queued responses (or raises queued exceptions) in order."""

    def __init__(self, *replies):
        self._replies = list(replies)
        self.calls: list[dict] = []

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        if not self._replies:
            raise AssertionError("unexpected extra HTTP call")
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


# --------------------------------------------------------------------------
# Realistic payload builders (shape copied from the live API response)
# --------------------------------------------------------------------------
def air_quality_payload(pm2_5=None, us_aqi=None, drop=(), times=None) -> dict:
    times = list(times) if times is not None else list(HOURS)
    count = len(times)
    hourly = {
        "time": times,
        "pm2_5": list(pm2_5) if pm2_5 is not None else [80.0] * count,
        "pm10": [150.0] * count,
        "carbon_monoxide": [400.0] * count,
        "nitrogen_dioxide": [40.0] * count,
        "sulphur_dioxide": [10.0] * count,
        "ozone": [30.0] * count,
        "us_aqi": list(us_aqi) if us_aqi is not None else [160] * count,
    }
    for name in drop:
        hourly.pop(name, None)
    return {
        "latitude": 28.61,
        "longitude": 77.2,
        "timezone": "UTC",
        "hourly_units": {"time": "iso8601", "pm2_5": "ug/m3"},
        "hourly": hourly,
    }


def weather_payload(drop=(), times=None) -> dict:
    times = list(times) if times is not None else list(HOURS)
    count = len(times)
    hourly = {
        "time": times,
        "temperature_2m": [15.0] * count,
        "relative_humidity_2m": [80] * count,
        "wind_speed_10m": [2.0] * count,
        "precipitation": [0.0] * count,
        "surface_pressure": [995.0] * count,
    }
    for name in drop:
        hourly.pop(name, None)
    return {"latitude": 28.61, "longitude": 77.2, "timezone": "UTC", "hourly": hourly}


def frame_of(pm2_5, us_aqi=None) -> pd.DataFrame:
    """A clean one-city frame with hourly UTC timestamps."""
    times = pd.date_range("2026-11-28", periods=len(pm2_5), freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "time": times,
            "pm2_5": pm2_5,
            "us_aqi": list(us_aqi) if us_aqi is not None else [160] * len(pm2_5),
        }
    )


# --------------------------------------------------------------------------
# 1. HTTP status handling
# --------------------------------------------------------------------------
def test_fetch_json_returns_payload_on_200():
    session = FakeSession(FakeResponse(200, {"ok": True}))
    assert ingest.fetch_json("https://example.test", {}, session=session, sleep=_no_sleep) == {"ok": True}
    assert len(session.calls) == 1


def test_fetch_json_does_not_retry_client_errors():
    """A 400 means our request is wrong - retrying wastes time and quota."""
    session = FakeSession(FakeResponse(400, {"error": True, "reason": "Latitude must be in range"}))
    with pytest.raises(ingest.IngestError, match="Latitude must be in range"):
        ingest.fetch_json("https://example.test", {}, session=session, sleep=_no_sleep)
    assert len(session.calls) == 1


def test_fetch_json_retries_server_errors_with_doubling_backoff():
    delays: list[float] = []
    session = FakeSession(
        FakeResponse(500, {"error": True}),
        FakeResponse(503, {"error": True}),
        FakeResponse(200, {"ok": True}),
    )
    payload = ingest.fetch_json("https://example.test", {}, session=session, sleep=delays.append)

    assert payload == {"ok": True}
    assert len(session.calls) == 3
    assert delays == [2.0, 4.0], "backoff must double: 2s then 4s"


def test_fetch_json_gives_up_after_max_retries():
    session = FakeSession(*[FakeResponse(503, {"error": True}) for _ in range(3)])
    with pytest.raises(ingest.IngestError, match="gave up after 3 attempts"):
        ingest.fetch_json("https://example.test", {}, session=session, sleep=_no_sleep)
    assert len(session.calls) == 3


def test_fetch_json_api_error_payload_raises_immediately():
    session = FakeSession(FakeResponse(200, {"error": True, "reason": "Latitude out of range"}))
    with pytest.raises(ingest.IngestError, match="Latitude out of range"):
        ingest.fetch_json("https://example.test", {}, session=session, sleep=_no_sleep)
    assert len(session.calls) == 1, "an explicit API error is not retryable"


# --------------------------------------------------------------------------
# 2. Timeouts and network failures
# --------------------------------------------------------------------------
def test_timeout_becomes_ingest_error():
    session = FakeSession(requests.Timeout())
    with pytest.raises(ingest.IngestError, match="timeout after 20s"):
        ingest.fetch_json("https://example.test", {}, session=session, max_retries=1, sleep=_no_sleep)


def test_timeout_is_retried_then_succeeds():
    session = FakeSession(requests.Timeout(), FakeResponse(200, {"ok": True}))
    payload = ingest.fetch_json("https://example.test", {}, session=session, sleep=_no_sleep)
    assert payload == {"ok": True}
    assert len(session.calls) == 2


def test_connection_error_is_wrapped_not_leaked():
    session = FakeSession(requests.ConnectionError("connection reset"))
    with pytest.raises(ingest.IngestError, match="ConnectionError"):
        ingest.fetch_json("https://example.test", {}, session=session, max_retries=1, sleep=_no_sleep)


def test_non_json_body_is_retried_then_raises():
    # A proxy or captive portal can answer 200 with HTML. All 3 attempts see
    # the same non-JSON body, so the caller gets one clear IngestError.
    session = FakeSession(
        *[FakeResponse(200, None, text="<html>maintenance</html>") for _ in range(3)]
    )
    with pytest.raises(ingest.IngestError, match="not valid JSON"):
        ingest.fetch_json("https://example.test", {}, session=session, sleep=_no_sleep)
    assert len(session.calls) == 3


# --------------------------------------------------------------------------
# 3. Payload shape validation
# --------------------------------------------------------------------------
def test_parse_hourly_matches_the_live_payload_shape():
    frame = ingest.parse_hourly(air_quality_payload(), config.AIR_QUALITY_HOURLY)

    assert list(frame.columns) == ["time", *config.AIR_QUALITY_HOURLY]
    assert len(frame) == len(HOURS)
    assert frame["time"].dt.tz is not None, "timestamps must be timezone-aware UTC"
    assert frame["time"].is_monotonic_increasing
    assert frame["pm2_5"].iloc[0] == pytest.approx(80.0)


def test_parse_hourly_rejects_missing_hourly_block():
    with pytest.raises(ingest.IngestError, match="no 'hourly' block"):
        ingest.parse_hourly({"latitude": 28.6}, ["pm2_5"])


def test_parse_hourly_rejects_missing_variable():
    payload = air_quality_payload(drop=("pm10",))
    with pytest.raises(ingest.IngestError, match="pm10"):
        ingest.parse_hourly(payload, config.AIR_QUALITY_HOURLY)


def test_parse_hourly_rejects_column_length_mismatch():
    payload = air_quality_payload()
    payload["hourly"]["pm2_5"] = payload["hourly"]["pm2_5"][:3]  # misaligned on purpose
    with pytest.raises(ingest.IngestError, match="different lengths"):
        ingest.parse_hourly(payload, config.AIR_QUALITY_HOURLY)


def test_parse_hourly_rejects_empty_payload():
    with pytest.raises(ingest.IngestError, match="zero hourly rows"):
        ingest.parse_hourly({"hourly": {"time": [], "pm2_5": []}}, ["pm2_5"])


# --------------------------------------------------------------------------
# 4. Null / invalid pollutant handling
# --------------------------------------------------------------------------
def test_short_gap_is_interpolated_and_counted():
    clean, report = ingest.handle_missing_values(frame_of([80.0, None, 100.0, 110.0]))

    assert clean["pm2_5"].notna().all()
    assert clean["pm2_5"].iloc[1] == pytest.approx(90.0)
    assert report["imputed"]["pm2_5"] == 1
    assert report["dropped_missing_target"] == 0


def test_long_gap_is_not_invented_and_rows_are_dropped():
    """A 10-hour hole must not be fabricated: the middle hours are dropped."""
    values = [80.0] + [None] * 10 + [140.0]
    clean, report = ingest.handle_missing_values(frame_of(values))

    assert report["imputed"]["pm2_5"] == 6, "3 hours filled from each edge"
    assert report["dropped_missing_target"] == 4, "the 4 middle hours stay missing"
    assert len(clean) == 8
    assert clean["pm2_5"].notna().all()


def test_all_null_pollutant_drops_every_row():
    clean, report = ingest.handle_missing_values(frame_of([None, None, None]))

    assert clean.empty
    assert report["rows_out"] == 0
    assert report["dropped_missing_target"] == 3


def test_negative_pollution_is_treated_as_missing():
    clean, report = ingest.handle_missing_values(frame_of([-5.0, 80.0, 90.0, 100.0]))

    assert report["out_of_range"]["pm2_5"] == 1
    assert (clean["pm2_5"] >= 0).all()


def test_impossible_values_are_treated_as_missing():
    clean, report = ingest.handle_missing_values(
        frame_of([5000.0, 80.0, 90.0, 100.0], us_aqi=[900, 160, 170, 180])
    )

    assert report["out_of_range"]["pm2_5"] == 1
    assert report["out_of_range"]["us_aqi"] == 1
    assert (clean["pm2_5"] <= 2000).all()
    assert (clean["us_aqi"] <= 500).all()


def test_null_in_non_target_column_is_kept_after_repair():
    """A gap in PM10 gets filled; it must never cause rows to disappear."""
    frame = frame_of([80.0, 90.0, 100.0])
    frame["pm10"] = [150.0, None, 170.0]

    clean, report = ingest.handle_missing_values(frame)

    assert len(clean) == 3
    assert clean["pm10"].notna().all()
    assert report["imputed"]["pm10"] == 1


def test_duplicate_timestamps_are_removed():
    frame = frame_of([80.0, 90.0, 100.0])
    duplicated = pd.concat([frame, frame.iloc[[1]]], ignore_index=True).sort_values("time")

    clean, report = ingest.handle_missing_values(duplicated)

    assert report["duplicates_removed"] == 1
    assert len(clean) == 3


# --------------------------------------------------------------------------
# 5. Per-city and batch behaviour
# --------------------------------------------------------------------------
def test_fetch_city_merges_air_quality_and_weather():
    session = FakeSession(
        FakeResponse(200, air_quality_payload()),
        FakeResponse(200, weather_payload()),
    )

    frame = ingest.fetch_city("Delhi", session=session, sleep=_no_sleep, past_days=1, forecast_days=1)

    assert len(frame) == len(HOURS)
    assert frame["city"].unique().tolist() == ["Delhi"]
    for column in ["pm2_5", "us_aqi", "temperature_2m", "wind_speed_10m", "surface_pressure"]:
        assert column in frame.columns, f"merged frame is missing {column}"

    air_call, weather_call = session.calls
    assert air_call["params"]["latitude"] == config.CITIES["Delhi"]["lat"]
    assert air_call["params"]["timezone"] == "UTC"
    assert air_call["timeout"] == config.REQUEST_TIMEOUT
    assert air_call["url"] == config.AIR_QUALITY_URL
    assert weather_call["url"] == config.WEATHER_URL
    assert frame.attrs["missing_report"]["rows_out"] == len(HOURS)


def test_fetch_city_rejects_unknown_city_without_network():
    with pytest.raises(ingest.IngestError, match="unknown city"):
        ingest.fetch_city("Atlantis", sleep=_no_sleep)


def test_fetch_city_rejects_non_overlapping_sources():
    session = FakeSession(
        FakeResponse(200, air_quality_payload()),
        FakeResponse(200, weather_payload(times=["2027-01-01T00:00", "2027-01-01T01:00"])),
    )
    with pytest.raises(ingest.IngestError, match="do not overlap"):
        ingest.fetch_city("Delhi", session=session, sleep=_no_sleep)


def test_ingest_all_isolates_a_failing_city(monkeypatch):
    """Mumbai fails, but Delhi and Pune must still come back with data."""

    def fake_fetch_city(city, **_kwargs):
        if city == "Mumbai":
            raise ingest.IngestError("HTTP 503 from air quality API")
        times = pd.date_range("2026-11-28", periods=3, freq="h", tz="UTC")
        frame = pd.DataFrame({"time": times, "pm2_5": [50.0] * 3})
        frame.insert(0, "city", city)
        frame.attrs["missing_report"] = {
            "imputed": {}, "out_of_range": {}, "dropped_missing_target": 0,
        }
        return frame

    monkeypatch.setattr(ingest, "fetch_city", fake_fetch_city)
    combined, results = ingest.ingest_all(["Delhi", "Mumbai", "Pune"], sleep=_no_sleep)

    by_city = {result.city: result for result in results}
    assert len(combined) == 6
    assert by_city["Mumbai"].error == "HTTP 503 from air quality API"
    assert by_city["Delhi"].rows == 3
    assert by_city["Pune"].rows == 3


def test_ingest_all_with_unknown_city_returns_empty_frame():
    combined, results = ingest.ingest_all(["Atlantis"], sleep=_no_sleep)

    assert combined.empty
    assert "unknown city" in results[0].error


def test_save_frame_writes_utc_csv(tmp_path):
    frame = pd.DataFrame(
        {
            "city": ["Delhi"],
            "time": pd.to_datetime(["2026-11-28T05:00:00Z"]),
            "pm2_5": [80.0],
        }
    )
    path = tmp_path / "out.csv"

    ingest.save_frame(frame, path)

    text = path.read_text(encoding="utf-8")
    assert "2026-11-28T05:00:00Z" in text
    assert "pm2_5" in text


# --------------------------------------------------------------------------
# 6. Live smoke test (opt-in)
# --------------------------------------------------------------------------
@pytest.mark.live
@pytest.mark.skipif(
    os.environ.get("URBANPULSE_LIVE") != "1",
    reason="set URBANPULSE_LIVE=1 to hit the real Open-Meteo API",
)
def test_live_open_meteo_returns_real_city_data():
    frame = ingest.fetch_city("Delhi", past_days=1, forecast_days=1)

    assert len(frame) > 24
    assert frame["pm2_5"].notna().all()
    assert frame["time"].dt.tz is not None
    assert (frame["relative_humidity_2m"].between(0, 100)).all()
    # Even against the real API, nothing may be stamped after the current hour.
    assert frame["time"].max() <= ingest.current_hour_utc()


# --------------------------------------------------------------------------
# 7. Observations only - the API also returns forecast hours
# --------------------------------------------------------------------------
NOW = datetime(2026, 11, 29, 0, 30, tzinfo=timezone.utc)


def test_current_hour_utc_floors_to_the_hour():
    assert ingest.current_hour_utc(NOW) == pd.Timestamp("2026-11-29T00:00:00Z")


def test_current_hour_utc_treats_a_naive_datetime_as_utc():
    naive = datetime(2026, 11, 29, 0, 30)
    assert ingest.current_hour_utc(naive) == pd.Timestamp("2026-11-29T00:00:00Z")


def test_drop_future_rows_keeps_the_current_hour():
    frame = pd.DataFrame(
        {
            "time": pd.date_range("2026-11-28T22:00", periods=5, freq="h", tz="UTC"),
            "pm2_5": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )

    observed, dropped = ingest.drop_future_rows(frame, now=NOW)

    assert len(observed) == 3, "22:00, 23:00 and the current hour 00:00 survive"
    assert observed["time"].max() == pd.Timestamp("2026-11-29T00:00:00Z")
    assert dropped == 2


def test_drop_future_rows_handles_an_empty_frame():
    observed, dropped = ingest.drop_future_rows(pd.DataFrame({"time": []}), now=NOW)
    assert observed.empty
    assert dropped == 0


def test_fetch_city_discards_forecast_hours():
    times = ["2026-11-28T22:00", "2026-11-28T23:00", "2026-11-29T00:00", "2026-11-29T12:00"]
    session = FakeSession(
        FakeResponse(200, air_quality_payload(times=times)),
        FakeResponse(200, weather_payload(times=times)),
    )

    frame = ingest.fetch_city("Delhi", session=session, sleep=_no_sleep, now=NOW)

    assert len(frame) == 3, "the 12:00 forecast hour must not reach the database"
    report = frame.attrs["missing_report"]
    assert report["dropped_future_hours"] == 1
    assert report["cutoff"] == "2026-11-29T00:00:00Z"
    assert (frame["time"] <= pd.Timestamp("2026-11-29T00:00:00Z")).all()


def test_fetch_city_fails_when_the_api_returns_only_forecasts():
    times = ["2026-11-29T12:00", "2026-11-29T13:00"]
    session = FakeSession(
        FakeResponse(200, air_quality_payload(times=times)),
        FakeResponse(200, weather_payload(times=times)),
    )

    with pytest.raises(ingest.IngestError, match="forecasts only"):
        ingest.fetch_city("Delhi", session=session, sleep=_no_sleep, now=NOW)

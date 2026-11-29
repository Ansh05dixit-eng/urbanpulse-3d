"""Tests for the Phase 5 recursive forecast helper.

What we are checking, and why each test earns its place:

1. The rebuilt feature row has EXACTLY the 18 training columns. If it drifts,
   the model raises a shape/column error at prediction time.
2. The lag / rolling / momentum / hour maths matches features.build_features.
   A silent off-by-one here would produce a believable but wrong curve.
3. The recursion really feeds predictions back in (step 2 depends on step 1).
4. Predictions are clipped to the physical range from config.VALUE_RANGES.
5. One broken city never kills the whole forecast batch.
"""

import sqlite3

import numpy as np
import pandas as pd
import pytest

from src import config, db, features, forecast

CITY = "Delhi"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
class _OffsetModel:
    """Tiny stand-in for a fitted sklearn model: predict(lag_1) + offset."""

    def __init__(self, offset: float = 0.0) -> None:
        self.offset = offset

    def predict(self, frame: pd.DataFrame):
        return frame["pm2_5_lag_1"].to_numpy(dtype=float) + self.offset


def fake_artifact(offset: float = 0.0) -> dict:
    """The same dict shape that train.train_city() saves with joblib."""
    return {"model": _OffsetModel(offset), "feature_columns": features.feature_columns()}


def make_connection(hours: int = 48) -> sqlite3.Connection:
    """In-memory database with ``hours`` hourly Delhi readings (100, 101, ...)."""
    connection = db.connect(":memory:")
    db.init_db(connection)
    ids = db.upsert_cities(connection)
    stamps = pd.date_range("2026-11-01T00:00:00Z", periods=hours, freq="h", tz="UTC")
    with connection:
        connection.executemany(
            """
            INSERT INTO readings (
                city_id, observed_at, pm2_5, pm10, us_aqi,
                temperature_2m, relative_humidity_2m, wind_speed_10m,
                precipitation, surface_pressure
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    ids[CITY],
                    stamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    100.0 + index,
                    150.0,
                    180.0,
                    25.0,
                    55.0,
                    8.0,
                    0.0,
                    1010.0,
                )
                for index, stamp in enumerate(stamps)
            ],
        )
    return connection


# --------------------------------------------------------------------------
# 1. The feature row
# --------------------------------------------------------------------------
def test_feature_row_has_exactly_the_training_columns():
    series = list(range(1, 31))
    row = forecast.build_feature_row(series, {}, "2026-11-01T06:00:00Z")
    assert list(row.keys()) == features.feature_columns()


def test_feature_row_lag_values_point_backwards_in_time():
    series = list(range(1, 31))          # ..., 29, 30 at the newest hour
    row = forecast.build_feature_row(series, {}, "2026-11-01T06:00:00Z")
    assert row["pm2_5_lag_1"] == 30.0
    assert row["pm2_5_lag_3"] == 28.0
    assert row["pm2_5_lag_24"] == 7.0


def test_feature_row_rolling_and_diff_features():
    series = list(range(1, 31))
    row = forecast.build_feature_row(series, {}, "2026-11-01T06:00:00Z")
    assert row["pm2_5_roll_3"] == pytest.approx(29.0)
    assert row["pm2_5_roll_24"] == pytest.approx(float(np.mean(range(7, 31))))
    assert row["pm2_5_diff_1"] == pytest.approx(1.0)
    assert row["pm2_5_diff_3"] == pytest.approx(3.0)


def test_feature_row_hour_is_cyclical_at_06_utc():
    row = forecast.build_feature_row(list(range(1, 31)), {}, "2026-11-01T06:00:00Z")
    assert row["hour_sin"] == pytest.approx(1.0, abs=1e-9)
    assert row["hour_cos"] == pytest.approx(0.0, abs=1e-9)


def test_feature_row_carries_the_weather_through():
    weather = {"temperature_2m": 31.5, "relative_humidity_2m": 40.0}
    row = forecast.build_feature_row(list(range(1, 31)), weather, "2026-11-01T06:00:00Z")
    assert row["temperature_2m"] == 31.5
    assert row["relative_humidity_2m"] == 40.0
    # Missing weather becomes NaN rather than a fake 0.0.
    assert np.isnan(row["wind_speed_10m"])


def test_feature_row_rejects_too_short_history():
    with pytest.raises(forecast.ForecastError, match="at least 24"):
        forecast.build_feature_row([1.0, 2.0, 3.0], {}, "2026-11-01T06:00:00Z")


# --------------------------------------------------------------------------
# 2. Reading the history
# --------------------------------------------------------------------------
def test_load_history_is_oldest_first_and_limited():
    connection = make_connection(hours=48)
    try:
        frame = forecast.load_history(connection, CITY, hours=30)
    finally:
        connection.close()

    assert len(frame) == 30
    assert frame["observed_at"].is_monotonic_increasing
    # Newest stored row must be the last row of the frame.
    assert frame["pm2_5"].iloc[-1] == 100.0 + 47


def test_load_history_raises_for_unknown_city():
    connection = make_connection(hours=10)
    try:
        with pytest.raises(forecast.ForecastError, match="no readings"):
            forecast.load_history(connection, "Atlantis")
    finally:
        connection.close()


# --------------------------------------------------------------------------
# 3. The recursion
# --------------------------------------------------------------------------
def test_recursive_forecast_returns_one_row_per_hour():
    connection = make_connection(hours=48)
    try:
        frame = forecast.recursive_forecast(
            connection, CITY, horizon=6, artifact=fake_artifact()
        )
    finally:
        connection.close()

    assert list(frame.columns) == ["forecast_time", "step_hours", "predicted_pm2_5"]
    assert len(frame) == 6
    assert frame["step_hours"].tolist() == [1, 2, 3, 4, 5, 6]
    gaps = frame["forecast_time"].diff().dropna().unique()
    assert list(gaps) == [pd.Timedelta(hours=1)]
    # Forecast starts one hour after the newest stored reading (2026-11-02 23:00).
    assert frame["forecast_time"].iloc[0] == pd.Timestamp("2026-11-03T00:00:00Z")


def test_recursive_forecast_feeds_its_own_predictions_back():
    connection = make_connection(hours=48)
    try:
        frame = forecast.recursive_forecast(
            connection, CITY, horizon=4, artifact=fake_artifact(offset=2.0)
        )
    finally:
        connection.close()

    # Each step adds 2 to the previous prediction, so step n is last + 2n.
    newest = 100.0 + 47
    expected = [newest + 2.0 * step for step in range(1, 5)]
    assert frame["predicted_pm2_5"].tolist() == pytest.approx(expected)


def test_recursive_forecast_clips_to_the_physical_range():
    connection = make_connection(hours=48)
    try:
        frame = forecast.recursive_forecast(
            connection, CITY, horizon=5, artifact=fake_artifact(offset=50_000.0)
        )
    finally:
        connection.close()

    low, high = config.VALUE_RANGES["pm2_5"]
    assert frame["predicted_pm2_5"].between(low, high).all()
    assert frame["predicted_pm2_5"].iloc[-1] == high


def test_recursive_forecast_rejects_a_zero_horizon():
    connection = make_connection(hours=48)
    try:
        with pytest.raises(forecast.ForecastError, match="at least 1"):
            forecast.recursive_forecast(connection, CITY, horizon=0)
    finally:
        connection.close()


# --------------------------------------------------------------------------
# 4. Batch behaviour
# --------------------------------------------------------------------------
def test_forecast_all_keeps_good_cities_when_one_fails():
    connection = make_connection(hours=48)
    try:
        forecasts, failures = forecast.forecast_all(
            connection, ["Delhi", "Atlantis"], horizon=3
        )
    finally:
        connection.close()

    assert list(forecasts) == ["Delhi"]
    assert len(forecasts["Delhi"]) == 3
    assert "Atlantis" in failures

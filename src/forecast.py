"""Phase 5a - the 24-hour forecast the dashboard draws.

WHY THIS FILE EXISTS
--------------------
Phase 3 trained models that answer ONE question: "what is PM2.5 one hour from
now?" A dashboard that only shows a single number is boring, and the Phase 5
brief asks for a 24-hour curve. So this module turns the one-hour model into a
24-hour forecast by *feeding its own predictions back in* - a technique called
**recursive forecasting**.

How one step works (this is the whole trick):

    hour t (known)  ->  model  ->  prediction for hour t+1
    hour t+1 becomes "known"    ->  model  ->  prediction for hour t+2
    ... repeated horizon times

Every step rebuilds the same 18 features the model was trained on, using the
growing list of predicted values for the lag / rolling / momentum columns.

THE HONEST LIMITATION (say this in interviews, never hide it)
-------------------------------------------------------------
* Weather is held constant at the last observed values. Open-Meteo does give a
  free 2-day weather forecast, but this Phase 5 build keeps the feature set
  identical to training, so the comparison stays fair. Tomorrow's weather feed
  is the obvious next improvement.
* Errors compound: step 24 is less trustworthy than step 1. The dashboard
  therefore prints the measured one-hour MAE next to the curve instead of
  pretending the far end is exact.

Run it (quick sanity check from the terminal):
    python -m src.forecast --city Delhi --horizon 24
"""

from __future__ import annotations

import argparse
import sqlite3
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from src import config, db, features, train

# How much stored history the helper reads. 48 hours is comfortably more than
# the longest lookback (24-hour lag / 24-hour rolling window) plus the 3-hour
# momentum feature, so every step has a complete feature vector.
HISTORY_HOURS = 48


class ForecastError(RuntimeError):
    """Raised when a city cannot be turned into a forecast."""


# --------------------------------------------------------------------------
# 1. Read the newest history for one city
# --------------------------------------------------------------------------
def load_history(
    connection: sqlite3.Connection,
    city: str,
    hours: int = HISTORY_HOURS,
) -> pd.DataFrame:
    """Return the last ``hours`` readings for a city, oldest first.

    ``ORDER BY ... DESC LIMIT ?`` then reversing is the efficient way to get
    "the newest N rows in chronological order": SQLite can walk the
    ``idx_readings_city_time`` index backwards and stop after N rows instead of
    sorting the whole table.
    """
    if hours < 1:
        raise ForecastError("hours must be at least 1")

    columns = [column for column in features.REQUIRED_COLUMNS if column != "observed_at"]
    query = f"""
        SELECT r.observed_at, {', '.join('r.' + column for column in columns)}
        FROM readings r
        JOIN cities c ON c.city_id = r.city_id
        WHERE c.name = ?
        ORDER BY r.observed_at DESC
        LIMIT ?
    """
    frame = pd.read_sql_query(query, connection, params=(city, int(hours)))
    if frame.empty:
        raise ForecastError(f"no readings stored for {city!r} - run src.ingest and src.db first")

    frame = frame.iloc[::-1].reset_index(drop=True)
    frame["observed_at"] = pd.to_datetime(frame["observed_at"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["observed_at"]).reset_index(drop=True)

    # A missing PM2.5 breaks every lag, so those hours cannot seed a forecast.
    frame = frame.dropna(subset=["pm2_5"]).reset_index(drop=True)
    if len(frame) < 2:
        raise ForecastError(f"{city}: not enough hourly PM2.5 values to forecast")
    return frame


# --------------------------------------------------------------------------
# 2. Build the exact 18 features for ONE future hour
# --------------------------------------------------------------------------
def build_feature_row(
    pm_history: Sequence[float],
    weather: Mapping[str, float],
    target_time,
    *,
    lags: list[int] | None = None,
    windows: tuple[int, ...] = features.ROLLING_WINDOWS,
) -> dict:
    """Rebuild the training feature vector for a single target hour.

    ``pm_history`` is the PM2.5 series, oldest first, ending at the newest
    *known* hour. ``weather`` is the weather at that same newest hour (held
    constant for the whole forecast). ``target_time`` decides the sin/cos hour.

    The maths mirrors ``features.build_features`` exactly:

        lag_n       = value n hours before the newest known hour
        roll_w      = mean of the last w hours
        diff_1 / 3  = newest hour minus the hour 1 / 3 steps earlier
    """
    lags = list(config.LAG_HOURS if lags is None else lags)
    windows = tuple(windows)
    series = [float(value) for value in pm_history]

    needed = max(max(lags), max(windows), 4)
    if len(series) < needed:
        raise ForecastError(
            f"need at least {needed} PM2.5 values to build the features, got {len(series)}"
        )

    row: dict[str, float] = {}
    for lag in lags:
        row[f"pm2_5_lag_{lag}"] = series[-lag]
    for window in windows:
        row[f"pm2_5_roll_{window}"] = float(np.mean(series[-window:]))
    row["pm2_5_diff_1"] = series[-1] - series[-2]
    row["pm2_5_diff_3"] = series[-1] - series[-4]

    for name in features.WEATHER_FEATURES:
        value = weather.get(name)
        row[name] = float("nan") if value is None or pd.isna(value) else float(value)

    hour = pd.Timestamp(target_time).hour
    row["hour_sin"] = float(np.sin(2 * np.pi * hour / 24.0))
    row["hour_cos"] = float(np.cos(2 * np.pi * hour / 24.0))
    return row


# --------------------------------------------------------------------------
# 3. Recursive forecast for one city
# --------------------------------------------------------------------------
def recursive_forecast(
    connection: sqlite3.Connection,
    city: str,
    *,
    horizon: int = config.FORECAST_HORIZON,
    artifact: Mapping | None = None,
    history_hours: int = HISTORY_HOURS,
) -> pd.DataFrame:
    """Forecast PM2.5 for the next ``horizon`` hours, one hour at a time.

    Returns a frame with ``forecast_time``, ``step_hours`` and
    ``predicted_pm2_5``. Predictions are clipped to the same physical range the
    ingestion layer accepts, so a wild tree output can never draw a
    nonsensical 9000 ug/m3 column on the map.
    """
    if horizon < 1:
        raise ForecastError("horizon must be at least 1 hour")

    history = load_history(connection, city, hours=history_hours)
    model = artifact if artifact is not None else train.load_model(city)

    series = [float(value) for value in history["pm2_5"].tolist()]
    last_row = history.iloc[-1]
    weather = {name: last_row[name] for name in features.WEATHER_FEATURES}
    start = pd.Timestamp(history["observed_at"].iloc[-1])

    low, high = config.VALUE_RANGES["pm2_5"]
    rows: list[dict] = []

    for step in range(1, horizon + 1):
        target_time = start + pd.Timedelta(hours=step)
        feature_row = build_feature_row(series, weather, target_time)
        frame = pd.DataFrame([feature_row])[list(model["feature_columns"])]
        predicted = float(np.ravel(train.predict(model, frame))[0])

        if not np.isfinite(predicted):
            raise ForecastError(f"{city}: model returned NaN at step {step}")

        predicted = float(np.clip(predicted, low, high))
        series.append(predicted)          # <- the recursion: feed it back in
        rows.append(
            {
                "forecast_time": target_time,
                "step_hours": step,
                "predicted_pm2_5": round(predicted, 2),
            }
        )

    return pd.DataFrame(rows)


def forecast_all(
    connection: sqlite3.Connection,
    cities: Sequence[str] | None = None,
    *,
    horizon: int = config.FORECAST_HORIZON,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Forecast every city, keeping going when one city fails.

    Same robustness rule as every other phase: one untrained or short city must
    never blank the whole dashboard, but it must be visible, so failures are
    returned instead of swallowed.
    """
    chosen = list(cities) if cities else list(config.CITIES)
    forecasts: dict[str, pd.DataFrame] = {}
    failures: dict[str, str] = {}

    for city in chosen:
        try:
            forecasts[city] = recursive_forecast(connection, city, horizon=horizon)
        except Exception as exc:  # noqa: BLE001 - one city must not stop the rest
            failures[city] = str(exc)
    return forecasts, failures


# --------------------------------------------------------------------------
# 4. CLI
# --------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recursive PM2.5 forecast.")
    parser.add_argument("--city", default="Delhi")
    parser.add_argument("--horizon", type=int, default=config.FORECAST_HORIZON)
    parser.add_argument("--db", default=str(config.DB_PATH))
    args = parser.parse_args(argv)

    connection = db.connect(args.db)
    db.init_db(connection)
    try:
        frame = recursive_forecast(connection, args.city, horizon=args.horizon)
    finally:
        connection.close()

    print(f"\n=== {args.horizon}h RECURSIVE FORECAST: {args.city} ===\n")
    print(frame.to_string(index=False))
    print("\nNote: weather is held at the latest observed values (see module docstring).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

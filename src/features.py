"""Phase 3a - feature engineering for the PM2.5 forecaster.

WHY THIS FILE EXISTS
--------------------
A model can only be as good as the columns you hand it. Raw hourly PM2.5 is
almost a random walk to a model; the useful signal is in *history* and
*weather*:

  * lag features      - "what was PM2.5 1, 2, 3, 6, 12 and 24 hours ago?"
  * rolling averages  - the 3h / 6h / 24h trend (smooths sensor noise)
  * momentum          - how fast is it rising or falling?
  * weather           - temperature, humidity, wind, rain, pressure
  * cyclical hour     - sin/cos of the hour we are predicting, because 23:00
                        and 00:00 are one hour apart but 23 and 0 are far
                        apart as plain numbers.

THE ONE RULE THAT MATTERS: NO LEAKAGE
-------------------------------------
Every feature for a row may only use information available *at or before* the
row's timestamp; the target is the **future** value. If you accidentally
include the current value of the target you get a beautiful score and a
useless model. That is why:

  * the target is ``pm2_5.shift(-horizon)``  (future),
  * lags are ``shift(+n)``                   (past),
  * rolling windows end at the current hour   (known now),
  * the hour features come from the *target* timestamp.

THE SECOND RULE: NO SHUFFLING
-----------------------------
Air quality is a time series. Random shuffling lets the model peek at "the
future" during training, which inflates metrics and never happens in
production. ``time_split`` keeps the last 20% of the timeline untouched as a
test set - the same way you would backtest a trading strategy.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config

# Columns the raw frame must bring in. Everything here is either the target or
# a piece of information a weather forecast gives you in advance.
WEATHER_FEATURES = list(config.WEATHER_HOURLY)
REQUIRED_COLUMNS = ["observed_at", "pm2_5", *WEATHER_FEATURES]

# Rolling windows (hours) used for the smoothed trend features.
ROLLING_WINDOWS = (3, 6, 24)

TARGET_COLUMN = "pm2_5"


class FeatureError(ValueError):
    """Raised when a frame cannot be turned into a supervised dataset."""


# --------------------------------------------------------------------------
# 1. Column naming helpers
# --------------------------------------------------------------------------
def lag_columns(lags: list[int] | None = None) -> list[str]:
    return [f"pm2_5_lag_{lag}" for lag in (config.LAG_HOURS if lags is None else lags)]


def rolling_columns(windows: tuple[int, ...] = ROLLING_WINDOWS) -> list[str]:
    return [f"pm2_5_roll_{window}" for window in windows]


def feature_columns(
    lags: list[int] | None = None,
    windows: tuple[int, ...] = ROLLING_WINDOWS,
) -> list[str]:
    """The exact, ordered list of feature names the models are trained on."""
    return (
        lag_columns(lags)
        + rolling_columns(windows)
        + ["pm2_5_diff_1", "pm2_5_diff_3"]
        + WEATHER_FEATURES
        + ["hour_sin", "hour_cos"]
    )


def warmup_rows(
    lags: list[int] | None = None,
    windows: tuple[int, ...] = ROLLING_WINDOWS,
) -> int:
    """How many leading rows have to be discarded before features are complete.

    The longest lookback wins: the 24-hour lag (and the 24-hour rolling mean)
    need 24 earlier rows, so the first 24 rows of any series are unusable.
    """
    longest_lag = max(config.LAG_HOURS if lags is None else lags)
    longest_window = max(windows)
    return int(max(longest_lag, longest_window, 3))


# --------------------------------------------------------------------------
# 2. The feature builder
# --------------------------------------------------------------------------
def build_features(
    frame: pd.DataFrame,
    *,
    horizon: int = 1,
    lags: list[int] | None = None,
    windows: tuple[int, ...] = ROLLING_WINDOWS,
) -> pd.DataFrame:
    """Turn raw hourly rows into a supervised dataset.

    Each output row is::

        observed_at | target_time | target | <features...>

    where ``target`` is PM2.5 ``horizon`` hours *after* ``observed_at``.

    Rows without a complete feature vector or target (the warm-up at the start,
    the tail at the end) are dropped rather than filled - fabricated features
    are worse than fewer rows.
    """
    if horizon < 1:
        raise FeatureError("horizon must be at least 1 hour")

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise FeatureError(f"frame is missing columns: {', '.join(missing)}")
    if frame.empty:
        raise FeatureError("frame has no rows")

    lags = list(config.LAG_HOURS if lags is None else lags)
    windows = tuple(windows)

    data = frame.loc[:, REQUIRED_COLUMNS].copy()
    data["observed_at"] = pd.to_datetime(data["observed_at"], utc=True, errors="coerce")
    data = data.dropna(subset=["observed_at"]).sort_values("observed_at").reset_index(drop=True)
    if data.empty:
        raise FeatureError("no parseable timestamps in frame")

    target_series = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")

    # ---- past: lags -------------------------------------------------------
    for lag in lags:
        data[f"pm2_5_lag_{lag}"] = target_series.shift(lag)

    # ---- past: rolling trend (window ends at the current hour) ------------
    for window in windows:
        data[f"pm2_5_roll_{window}"] = target_series.rolling(
            window=window, min_periods=window
        ).mean()

    # ---- past: momentum ---------------------------------------------------
    data["pm2_5_diff_1"] = target_series.diff(1)
    data["pm2_5_diff_3"] = target_series.diff(3)

    # ---- future: the thing we predict ------------------------------------
    data["target"] = target_series.shift(-horizon)
    data["target_time"] = data["observed_at"].shift(-horizon)

    # ---- cyclical time of the TARGET hour (sin/cos beats plain 0-23) -----
    target_hour = data["target_time"].dt.hour
    data["hour_sin"] = np.sin(2 * np.pi * target_hour / 24.0)
    data["hour_cos"] = np.cos(2 * np.pi * target_hour / 24.0)

    columns = feature_columns(lags, windows)
    complete = data[columns + ["target", "target_time"]].notna().all(axis=1)
    dataset = data.loc[complete, ["observed_at", "target_time", "target", *columns]]

    if dataset.empty:
        raise FeatureError(
            "series too short: need more than "
            f"{warmup_rows(lags, windows) + horizon} hourly rows, got {len(data)}"
        )

    return dataset.reset_index(drop=True)


# --------------------------------------------------------------------------
# 3. Loading one city's history from SQLite
# --------------------------------------------------------------------------
def build_dataset(
    connection: sqlite3.Connection,
    city: str,
    *,
    horizon: int = 1,
    lags: list[int] | None = None,
    windows: tuple[int, ...] = ROLLING_WINDOWS,
) -> pd.DataFrame:
    """Read one city's stored readings and build its supervised dataset."""
    query = f"""
        SELECT r.observed_at, {', '.join(['r.' + c for c in ['pm2_5', *WEATHER_FEATURES]])}
        FROM readings r
        JOIN cities c ON c.city_id = r.city_id
        WHERE c.name = ?
        ORDER BY r.observed_at
    """
    frame = pd.read_sql_query(query, connection, params=(city,))
    if frame.empty:
        raise FeatureError(f"no readings stored for {city!r} - run src.db first")
    return build_features(frame, horizon=horizon, lags=lags, windows=windows)


# --------------------------------------------------------------------------
# 4. Strictly time-based split
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class TimeSplit:
    """Train/test frames plus the timestamp where the future begins."""

    train: pd.DataFrame
    test: pd.DataFrame
    split_time: pd.Timestamp

    def summary(self) -> dict:
        return {
            "train_rows": int(len(self.train)),
            "test_rows": int(len(self.test)),
            "train_from": str(self.train["observed_at"].min()),
            "train_to": str(self.train["observed_at"].max()),
            "test_from": str(self.test["observed_at"].min()),
            "test_to": str(self.test["observed_at"].max()),
            "split_time": str(self.split_time),
        }


def time_split(
    dataset: pd.DataFrame,
    test_fraction: float = config.TEST_FRACTION,
) -> TimeSplit:
    """Cut the LAST ``test_fraction`` of the timeline off as the test set.

    No shuffling, ever: the model is trained only on the past and scored on
    the future, exactly like a real deployment.
    """
    if not 0.0 < test_fraction < 1.0:
        raise FeatureError("test_fraction must be between 0 and 1")
    if len(dataset) < 2:
        raise FeatureError("need at least 2 rows to split into train and test")

    ordered = dataset.sort_values("observed_at").reset_index(drop=True)
    split_index = int(round(len(ordered) * (1.0 - test_fraction)))
    split_index = max(1, min(split_index, len(ordered) - 1))

    train = ordered.iloc[:split_index].reset_index(drop=True)
    test = ordered.iloc[split_index:].reset_index(drop=True)

    # Guard rails: fail loudly if the ordering assumption ever breaks.
    if train["observed_at"].max() >= test["observed_at"].min():
        raise FeatureError("split leaked: train timestamps overlap the test period")

    return TimeSplit(train=train, test=test, split_time=test["observed_at"].min())

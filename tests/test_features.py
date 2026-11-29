"""Phase 3 tests - feature builder and time-based split (src/features.py).

The most important property tested here is NO LEAKAGE: a feature for hour t may
only use data from hour t or earlier, and the target must be the future value.
If these tests pass, the model is being scored honestly.

Run:
    python -m pytest tests/test_features.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config, db, features

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def make_frame(hours: int = 72, pm: list[float] | None = None, city: str = "Delhi") -> pd.DataFrame:
    """A clean hourly frame shaped like one city's Phase 1/2 output."""
    stamps = pd.date_range("2026-11-22T00:00:00Z", periods=hours, freq="h", tz="UTC")
    values = pm if pm is not None else [10.0 + index for index in range(hours)]
    assert len(values) == hours

    frame = pd.DataFrame(
        {
            "observed_at": stamps,
            "pm2_5": values,
            "temperature_2m": 20.0,
            "relative_humidity_2m": 60.0,
            "wind_speed_10m": 3.0,
            "precipitation": 0.0,
            "surface_pressure": 1000.0,
        }
    )
    # Every other stored measurement column, so the frame can also be loaded
    # into SQLite by db.load_csv without complaint.
    for column in db.READING_COLUMNS:
        if column not in frame.columns:
            frame[column] = 0.0
    return frame


def seed_database(tmp_path, city: str = "Delhi", hours: int = 72, pm=None):
    """Create a real SQLite database with one city of hourly data."""
    connection = db.connect(tmp_path / "features.db")
    db.init_db(connection)

    frame = make_frame(hours=hours, pm=pm, city=city)
    frame = frame.assign(city=city, time=frame["observed_at"].astype(str))
    csv_path = tmp_path / "seed.csv"
    frame.to_csv(csv_path, index=False)
    db.load_csv(connection, csv_path)
    return connection


# --------------------------------------------------------------------------
# 1. Shape and completeness
# --------------------------------------------------------------------------
def test_dataset_length_equals_rows_minus_warmup_and_horizon():
    dataset = features.build_features(make_frame(hours=72))

    expected = 72 - features.warmup_rows() - 1
    assert len(dataset) == expected == 47


def test_dataset_has_no_missing_values():
    dataset = features.build_features(make_frame(hours=72))
    assert dataset.isna().sum().sum() == 0


def test_dataset_row_order_is_chronological():
    dataset = features.build_features(make_frame(hours=72))
    assert dataset["observed_at"].is_monotonic_increasing


def test_feature_list_is_unique_and_matches_dataset_columns():
    dataset = features.build_features(make_frame(hours=72))
    columns = features.feature_columns()

    assert len(columns) == len(set(columns))
    assert list(dataset.columns) == ["observed_at", "target_time", "target", *columns]


# --------------------------------------------------------------------------
# 2. No leakage: lags look back, target looks forward
# --------------------------------------------------------------------------
def test_lag_features_hold_the_actual_past_values():
    frame = make_frame(hours=72)          # pm2_5 at hour i is 10 + i
    dataset = features.build_features(frame)
    source = frame.set_index("observed_at")["pm2_5"]

    for row in dataset.head(5).itertuples(index=False):
        for lag in config.LAG_HOURS:
            past_time = row.observed_at - pd.Timedelta(hours=lag)
            assert getattr(row, f"pm2_5_lag_{lag}") == pytest.approx(source.loc[past_time])


def test_target_is_the_future_value():
    frame = make_frame(hours=72)
    dataset = features.build_features(frame)
    source = frame.set_index("observed_at")["pm2_5"]

    for row in dataset.head(5).itertuples(index=False):
        assert row.target == pytest.approx(source.loc[row.target_time])


def test_target_time_is_one_hour_ahead_for_hourly_data():
    dataset = features.build_features(make_frame(hours=72))
    offsets = dataset["target_time"] - dataset["observed_at"]
    assert offsets.eq(pd.Timedelta(hours=1)).all()


def test_horizon_two_predicts_two_hours_ahead():
    dataset = features.build_features(make_frame(hours=72), horizon=2)

    assert len(dataset) == 72 - features.warmup_rows() - 2
    offsets = dataset["target_time"] - dataset["observed_at"]
    assert offsets.eq(pd.Timedelta(hours=2)).all()


def test_rolling_mean_ends_at_the_current_hour():
    frame = make_frame(hours=72)
    dataset = features.build_features(frame)
    source = frame.set_index("observed_at")["pm2_5"]

    row = dataset.iloc[3]
    window = [source.loc[row.observed_at - pd.Timedelta(hours=offset)] for offset in (2, 1, 0)]
    assert row["pm2_5_roll_3"] == pytest.approx(np.mean(window))


def test_rolling_mean_never_sees_the_future():
    # A single enormous spike at one hour. The row BEFORE the spike must not
    # know about it; the row OF the spike may include it (it is "now").
    spike_index = 40
    pm = [10.0] * 72
    pm[spike_index] = 1000.0
    dataset = features.build_features(make_frame(hours=72, pm=pm))

    before = dataset[dataset["observed_at"] == pd.Timestamp("2026-11-23T15:00:00Z")].iloc[0]
    at_spike = dataset[dataset["observed_at"] == pd.Timestamp("2026-11-23T16:00:00Z")].iloc[0]

    assert before["pm2_5_roll_3"] == pytest.approx(10.0), "leak: future spike visible"
    assert at_spike["pm2_5_roll_3"] == pytest.approx((10.0 + 10.0 + 1000.0) / 3)
    # The 15:00 row's TARGET is the 16:00 spike - that is the future it must
    # predict. Its features stay clean, which is exactly the honest setup.
    assert before["target"] == pytest.approx(1000.0)


def test_momentum_features_are_current_minus_past():
    frame = make_frame(hours=72)
    dataset = features.build_features(frame)
    source = frame.set_index("observed_at")["pm2_5"]
    row = dataset.iloc[5]

    assert row["pm2_5_diff_1"] == pytest.approx(
        source.loc[row.observed_at] - source.loc[row.observed_at - pd.Timedelta(hours=1)]
    )
    assert row["pm2_5_diff_3"] == pytest.approx(
        source.loc[row.observed_at] - source.loc[row.observed_at - pd.Timedelta(hours=3)]
    )


# --------------------------------------------------------------------------
# 3. Cyclical time features
# --------------------------------------------------------------------------
def test_hour_features_are_cyclical_and_bounded():
    dataset = features.build_features(make_frame(hours=72))

    assert dataset["hour_sin"].between(-1.0, 1.0).all()
    assert dataset["hour_cos"].between(-1.0, 1.0).all()
    squares = dataset["hour_sin"] ** 2 + dataset["hour_cos"] ** 2
    assert np.allclose(squares, 1.0)


def test_hour_features_describe_the_target_hour():
    dataset = features.build_features(make_frame(hours=72))
    expected = np.sin(2 * np.pi * dataset["target_time"].dt.hour / 24.0)

    assert np.allclose(dataset["hour_sin"], expected)


# --------------------------------------------------------------------------
# 4. Error handling
# --------------------------------------------------------------------------
def test_build_features_rejects_missing_columns():
    frame = make_frame(hours=72).drop(columns=["wind_speed_10m"])
    with pytest.raises(features.FeatureError, match="missing columns"):
        features.build_features(frame)


def test_build_features_rejects_series_that_is_too_short():
    with pytest.raises(features.FeatureError, match="too short"):
        features.build_features(make_frame(hours=20))


def test_build_features_rejects_bad_horizon():
    with pytest.raises(features.FeatureError, match="horizon"):
        features.build_features(make_frame(hours=72), horizon=0)


def test_build_features_rejects_empty_frame():
    with pytest.raises(features.FeatureError, match="no rows"):
        features.build_features(make_frame(hours=72).iloc[0:0])


# --------------------------------------------------------------------------
# 5. Time-based split
# --------------------------------------------------------------------------
def test_time_split_keeps_the_future_untouched():
    dataset = features.build_features(make_frame(hours=120))
    split = features.time_split(dataset, test_fraction=0.2)

    assert split.train["observed_at"].max() < split.test["observed_at"].min()
    assert split.split_time == split.test["observed_at"].min()
    assert len(split.train) + len(split.test) == len(dataset)


def test_time_split_uses_the_requested_fraction():
    dataset = features.build_features(make_frame(hours=120))   # 95 rows
    split = features.time_split(dataset, test_fraction=0.2)

    assert len(split.test) == pytest.approx(len(dataset) * 0.2, abs=1)
    assert len(split.train) == len(dataset) - len(split.test)


def test_time_split_has_no_overlapping_timestamps():
    dataset = features.build_features(make_frame(hours=120))
    split = features.time_split(dataset)

    overlap = set(split.train["observed_at"]) & set(split.test["observed_at"])
    assert overlap == set()


def test_time_split_summary_reports_the_windows():
    dataset = features.build_features(make_frame(hours=120))
    summary = features.time_split(dataset).summary()

    assert summary["train_rows"] > 0
    assert summary["test_rows"] > 0
    assert summary["train_to"] < summary["test_from"]


def test_time_split_rejects_bad_fraction():
    dataset = features.build_features(make_frame(hours=72))
    for bad in (0.0, 1.0, -0.2, 1.5):
        with pytest.raises(features.FeatureError, match="test_fraction"):
            features.time_split(dataset, test_fraction=bad)


def test_time_split_rejects_tiny_dataset():
    with pytest.raises(features.FeatureError, match="at least 2 rows"):
        features.time_split(pd.DataFrame({"observed_at": [], "target": []}))


# --------------------------------------------------------------------------
# 6. Reading a city straight out of SQLite
# --------------------------------------------------------------------------
def test_build_dataset_reads_one_city_from_sqlite(tmp_path):
    connection = seed_database(tmp_path, city="Delhi", hours=72)
    try:
        dataset = features.build_dataset(connection, "Delhi")
    finally:
        connection.close()

    assert len(dataset) == 47
    assert pd.api.types.is_datetime64_any_dtype(dataset["observed_at"])
    assert dataset["observed_at"].dt.tz is not None, "timestamps must stay UTC-aware"


def test_build_dataset_rejects_city_without_readings(tmp_path):
    connection = seed_database(tmp_path, city="Delhi", hours=72)
    try:
        with pytest.raises(features.FeatureError, match="no readings"):
            features.build_dataset(connection, "Chennai")
    finally:
        connection.close()

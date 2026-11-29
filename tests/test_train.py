"""Phase 3 tests - metrics, baseline comparison and model artifacts (src/train.py).

These tests answer the questions a reviewer will ask:
  * Is MAE/RMSE computed correctly? (hand-checked numbers)
  * Is the baseline comparison using the same code path? (yes, evaluate())
  * Are results reproducible? (fixed random_state)
  * Does training save something the dashboard can load again?

Run:
    python -m pytest tests/test_train.py -v
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src import db, features, train

# Small forest so the tests stay fast; production defaults live in src/train.py.
FAST_RF = {"n_estimators": 40, "n_jobs": 1, "random_state": 42}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def make_frame(hours: int = 140, city: str = "Delhi") -> pd.DataFrame:
    """Hourly data with a daily cycle plus weather noise - learnable signal."""
    stamps = pd.date_range("2026-11-22T00:00:00Z", periods=hours, freq="h", tz="UTC")
    hour = np.arange(hours) % 24
    pm = 40.0 + 25.0 * np.sin(2 * np.pi * hour / 24.0) + np.arange(hours) * 0.1

    frame = pd.DataFrame(
        {
            "observed_at": stamps,
            "pm2_5": pm,
            "temperature_2m": 20.0 + np.cos(2 * np.pi * hour / 24.0),
            "relative_humidity_2m": 60.0 - hour * 0.2,
            "wind_speed_10m": 3.0 + 0.1 * hour,
            "precipitation": 0.0,
            "surface_pressure": 1000.0,
        }
    )
    for column in db.READING_COLUMNS:
        if column not in frame.columns:
            frame[column] = 0.0
    return frame.assign(city=city)


def seed_database(tmp_path, city: str = "Delhi", hours: int = 140):
    connection = db.connect(tmp_path / "train.db")
    db.init_db(connection)

    frame = make_frame(hours=hours, city=city)
    frame = frame.assign(time=frame["observed_at"].astype(str))
    csv_path = tmp_path / f"seed_{city}.csv"
    frame.to_csv(csv_path, index=False)
    db.load_csv(connection, csv_path)
    return connection


@pytest.fixture()
def trained(tmp_path):
    """Train Delhi once on a small forest and return (connection, result, output_dir)."""
    connection = seed_database(tmp_path)
    output_dir = tmp_path / "models"
    result = train.train_city(
        connection,
        "Delhi",
        output_dir=output_dir,
        rf_params=FAST_RF,
    )
    yield connection, result, output_dir
    connection.close()


# --------------------------------------------------------------------------
# 1. Metric maths (hand-checked)
# --------------------------------------------------------------------------
def test_evaluate_perfect_predictions():
    metrics = train.evaluate([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])

    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["r2"] == pytest.approx(1.0)
    assert metrics["bias"] == pytest.approx(0.0)
    assert metrics["n"] == 3


def test_evaluate_known_values():
    # errors: 0, 0, 1  -> MAE 1/3, RMSE sqrt(1/3); R2 = 1 - SSE/SST = 1 - 0.5
    metrics = train.evaluate([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])

    assert metrics["mae"] == pytest.approx(1.0 / 3.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(1.0 / 3.0))
    assert metrics["r2"] == pytest.approx(0.5)


def test_evaluate_bias_sign_shows_direction():
    over = train.evaluate([10.0, 10.0], [12.0, 13.0])
    under = train.evaluate([10.0, 10.0], [8.0, 7.0])

    assert over["bias"] > 0, "positive bias = we warn too high"
    assert under["bias"] < 0


def test_evaluate_mape_ignores_zero_actuals():
    metrics = train.evaluate([0.0, 100.0], [10.0, 110.0])

    assert metrics["mape_pct"] == pytest.approx(10.0), "only the 100 row counts"


def test_evaluate_rejects_length_mismatch():
    with pytest.raises(train.TrainingError, match="length mismatch"):
        train.evaluate([1.0, 2.0], [1.0])


def test_evaluate_rejects_empty_input():
    with pytest.raises(train.TrainingError, match="zero rows"):
        train.evaluate([], [])


def test_evaluate_rejects_nan_actuals():
    with pytest.raises(train.TrainingError, match="NaN"):
        train.evaluate([1.0, float("nan")], [1.0, 2.0])


def test_improvement_pct_is_relative_to_the_baseline():
    assert train.improvement_pct(8.0, 10.0) == pytest.approx(20.0)
    assert train.improvement_pct(12.0, 10.0) == pytest.approx(-20.0), "worse than baseline"
    assert train.improvement_pct(1.0, 0.0) == pytest.approx(0.0), "guards divide-by-zero"


# --------------------------------------------------------------------------
# 2. The naive persistence baseline
# --------------------------------------------------------------------------
def test_naive_persistence_uses_the_latest_observation():
    dataset = pd.DataFrame(
        {
            "target": [10.0, 20.0, 30.0],
            "pm2_5_lag_1": [9.0, 20.0, 40.0],
        }
    )
    metrics = train.naive_persistence(dataset)

    manual = train.evaluate(dataset["target"], dataset["pm2_5_lag_1"])
    assert metrics == pytest.approx(manual)
    assert metrics["mae"] == pytest.approx(11.0 / 3.0)


# --------------------------------------------------------------------------
# 3. Training one city
# --------------------------------------------------------------------------
def test_train_city_returns_complete_metrics(trained):
    _, result, _ = trained

    assert result["model_name"] in {"linear_regression", "random_forest"}
    for key in ("mae", "rmse", "r2", "bias", "n"):
        assert key in result["metrics"]
    assert result["metrics"]["n"] == result["test_rows"]
    assert result["train_rows"] > result["test_rows"]
    assert result["baseline_metrics"]["n"] == result["test_rows"]


def test_train_city_compares_all_three_approaches(trained):
    _, result, _ = trained

    assert set(result["all_models"]) == {
        "linear_regression",
        "random_forest",
        "naive_persistence",
    }


def test_best_model_has_the_lowest_rmse(trained):
    _, result, _ = trained
    model_rmses = {
        name: metrics["rmse"]
        for name, metrics in result["all_models"].items()
        if name != "naive_persistence"
    }
    assert result["metrics"]["rmse"] == pytest.approx(min(model_rmses.values()))


def test_training_saves_a_loadable_artifact(trained):
    connection, result, output_dir = trained
    path = output_dir / train.MODEL_FILENAME.format(city="Delhi")

    assert path.is_file()
    artifact = train.load_model("Delhi", output_dir=output_dir)
    assert artifact["city"] == "Delhi"
    assert artifact["feature_columns"] == features.feature_columns()
    assert artifact["model_name"] == result["model_name"]


def test_saved_model_can_predict_new_rows(trained):
    connection, _, output_dir = trained
    artifact = train.load_model("Delhi", output_dir=output_dir)
    dataset = features.build_dataset(connection, "Delhi")
    split = features.time_split(dataset)

    predictions = train.predict(artifact, split.test)

    assert len(predictions) == len(split.test)
    assert np.isfinite(predictions).all()


def test_prediction_rejects_frame_missing_features(trained):
    _, _, output_dir = trained
    artifact = train.load_model("Delhi", output_dir=output_dir)
    with pytest.raises(train.TrainingError, match="missing"):
        train.predict(artifact, pd.DataFrame({"pm2_5_lag_1": [1.0]}))


def test_training_is_reproducible(tmp_path):
    connection = seed_database(tmp_path)
    output_dir = tmp_path / "models"
    try:
        first = train.train_city(connection, "Delhi", output_dir=output_dir, rf_params=FAST_RF)
        second = train.train_city(connection, "Delhi", output_dir=output_dir, rf_params=FAST_RF)
    finally:
        connection.close()

    assert first["all_models"]["random_forest"]["rmse"] == pytest.approx(
        second["all_models"]["random_forest"]["rmse"]
    )


def test_training_never_uses_future_rows(tmp_path):
    """The first test row is later than every training row - by construction."""
    connection = seed_database(tmp_path)
    try:
        result = train.train_city(
            connection, "Delhi", output_dir=tmp_path / "models", rf_params=FAST_RF
        )
    finally:
        connection.close()

    assert result["split"]["train_to"] < result["split"]["test_from"]


# --------------------------------------------------------------------------
# 4. Training all cities + metrics.json
# --------------------------------------------------------------------------
def test_train_all_writes_metrics_json(tmp_path):
    connection = seed_database(tmp_path, city="Delhi")
    # A second city in the same database.
    frame = make_frame(city="Mumbai")
    frame = frame.assign(time=frame["observed_at"].astype(str))
    csv_path = tmp_path / "mumbai.csv"
    frame.to_csv(csv_path, index=False)
    db.load_csv(connection, csv_path)

    output_dir = tmp_path / "models"
    try:
        payload = train.train_all(
            connection, cities=["Delhi", "Mumbai"], output_dir=output_dir, rf_params=FAST_RF
        )
    finally:
        connection.close()

    assert set(payload["cities"]) == {"Delhi", "Mumbai"}
    assert len(payload["ranking"]) == 2
    # Ranking is ordered best (lowest RMSE) first.
    rmses = [row["rmse"] for row in payload["ranking"]]
    assert rmses == sorted(rmses)

    saved = json.loads((output_dir / train.METRICS_FILENAME).read_text(encoding="utf-8"))
    assert saved["target"] == "pm2_5"
    assert saved["horizon_hours"] == 1
    assert saved["feature_columns"] == features.feature_columns()
    assert "Delhi" in saved["cities"]


def test_train_all_isolates_a_broken_city(tmp_path):
    connection = seed_database(tmp_path, city="Delhi")
    output_dir = tmp_path / "models"
    try:
        payload = train.train_all(
            connection,
            cities=["Delhi", "GhostTown"],   # GhostTown has no readings
            output_dir=output_dir,
            rf_params=FAST_RF,
        )
    finally:
        connection.close()

    assert "Delhi" in payload["cities"]
    assert "GhostTown" in payload["failures"]
    assert payload["failures"]["GhostTown"]


def test_train_all_raises_when_nothing_can_be_trained(tmp_path):
    connection = db.connect(tmp_path / "empty.db")
    db.init_db(connection)
    try:
        with pytest.raises(train.TrainingError, match="no city trained"):
            train.train_all(connection, cities=["Delhi"], output_dir=tmp_path / "models")
    finally:
        connection.close()


# --------------------------------------------------------------------------
# 5. Artifact helpers
# --------------------------------------------------------------------------
def test_load_model_gives_a_clear_error_when_missing(tmp_path):
    with pytest.raises(train.TrainingError, match="no trained model"):
        train.load_model("Delhi", output_dir=tmp_path / "nope")


def test_load_metrics_returns_empty_dict_before_training(tmp_path):
    assert train.load_metrics(output_dir=tmp_path / "nope") == {}

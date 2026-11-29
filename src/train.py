"""Phase 3b - train, evaluate and save the PM2.5 forecasters.

WHY THIS FILE EXISTS
--------------------
Anyone can call ``model.fit()``. A professional can answer: *is it actually
better than doing nothing?* So every training run here reports THREE numbers on
the same untouched future window:

  1. naive persistence - "tomorrow's PM2.5 = this hour's PM2.5"
  2. Linear Regression - the honest simple baseline model
  3. Random Forest     - the flexible model that usually wins

If a model cannot beat persistence it is not adding value, and you should say
so rather than hide it. That comparison is the whole point of this module.

Metrics used (and what they mean to a non-ML person):
  MAE  - average miss in ug/m3. "We are typically off by X."  Easy to explain.
  RMSE - same units but punishes big misses harder. Useful for alerts: a
         model that occasionally misses a spike by 80 is dangerous.
  R2   - share of the variance explained (1.0 = perfect, 0 = no better than
         the mean, negative = worse than the mean).
  BIAS - mean(predicted - actual). Positive means we systematically over-warn.

Artifacts land in models/:
    pm25_<city>.joblib  - the fitted model + its feature list + metrics
    metrics.json        - all cities, so the dashboard/report never hard-codes numbers

Run it:
    python -m src.train                        # all six cities
    python -m src.train --cities Delhi Mumbai  # just two
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config, db, features

logger = logging.getLogger(__name__)

MODEL_FILENAME = "pm25_{city}.joblib"
METRICS_FILENAME = "metrics.json"

# Random Forest settings. A fixed random_state makes results reproducible -
# in a portfolio project, a reviewer must be able to rerun and get the same MAE.
RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": -1,
}

# Linear Regression must be scaled: PM2.5 (0-250) and hour_sin (-1..1) live on
# wildly different scales, and the coefficients become unstable without it.
LINEAR_PARAMS = {"fit_intercept": True}


class TrainingError(RuntimeError):
    """Raised when a model cannot be trained or a metric cannot be computed."""


# --------------------------------------------------------------------------
# 1. Metrics
# --------------------------------------------------------------------------
def evaluate(y_true: Sequence[float], y_pred: Sequence[float]) -> dict:
    """Compute MAE / RMSE / R2 / bias for one set of predictions.

    Kept in one place so the baseline and the real models are compared with
    exactly the same code - otherwise the comparison is not fair.
    """
    actual = np.asarray(y_true, dtype=float).ravel()
    predicted = np.asarray(y_pred, dtype=float).ravel()

    if actual.size == 0:
        raise TrainingError("cannot evaluate on zero rows")
    if actual.size != predicted.size:
        raise TrainingError(
            f"length mismatch: {actual.size} actual vs {predicted.size} predicted"
        )
    if not np.isfinite(actual).all():
        raise TrainingError("actual values contain NaN/inf - check the feature builder")

    mae = mean_absolute_error(actual, predicted)
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    bias = float(np.mean(predicted - actual))

    # R2 is undefined for a single row; report NaN instead of crashing.
    r2 = float(r2_score(actual, predicted)) if actual.size >= 2 else float("nan")

    # MAPE only where the true value is non-zero; PM2.5 can legitimately be 0.
    non_zero = actual != 0
    mape = (
        float(np.mean(np.abs((actual[non_zero] - predicted[non_zero]) / actual[non_zero])) * 100)
        if non_zero.any()
        else float("nan")
    )

    return {
        "mae": float(mae),
        "rmse": rmse,
        "r2": r2,
        "bias": bias,
        "mape_pct": mape,
        "n": int(actual.size),
    }


def naive_persistence(dataset: pd.DataFrame) -> dict:
    """The benchmark: predict the next hour using the current hour's value.

    ``pm2_5_lag_1`` is exactly "the value one hour before the target", i.e.
    the latest observation available at forecast time. Any real model must
    beat this to justify its existence.
    """
    return evaluate(dataset["target"], dataset["pm2_5_lag_1"])


def improvement_pct(model_rmse: float, baseline_rmse: float) -> float:
    """How much RMSE a model removes versus the baseline, in percent."""
    if baseline_rmse <= 0:
        return 0.0
    return float((baseline_rmse - model_rmse) / baseline_rmse * 100.0)


# --------------------------------------------------------------------------
# 2. Building the models
# --------------------------------------------------------------------------
def build_linear_model() -> Pipeline:
    """Scaling + Linear Regression, in one object so it can be saved as-is."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression(**LINEAR_PARAMS)),
        ]
    )


def build_random_forest(params: Mapping | None = None) -> RandomForestRegressor:
    """Random Forest with fixed defaults, overridable for tests."""
    merged = {**RF_PARAMS, **dict(params or {})}
    return RandomForestRegressor(**merged)


def _top_importances(model, columns: Sequence[str], limit: int = 5) -> list[dict]:
    """The features the forest leaned on most - great material for the report."""
    if not hasattr(model, "feature_importances_"):
        return []
    pairs = sorted(
        zip(columns, model.feature_importances_), key=lambda pair: pair[1], reverse=True
    )
    return [
        {"feature": name, "importance": round(float(value), 4)}
        for name, value in pairs[:limit]
    ]


# --------------------------------------------------------------------------
# 3. Training one city
# --------------------------------------------------------------------------
def train_city(
    connection: sqlite3.Connection,
    city: str,
    *,
    output_dir: Path | str = config.MODELS_DIR,
    horizon: int = 1,
    test_fraction: float = config.TEST_FRACTION,
    lags: list[int] | None = None,
    windows: tuple[int, ...] = features.ROLLING_WINDOWS,
    rf_params: Mapping | None = None,
) -> dict:
    """Train both models for one city, score them on the future, save the winner.

    Returns a JSON-safe dict (no model objects) so it can go straight into
    models/metrics.json and be printed as a table.
    """
    dataset = features.build_dataset(
        connection, city, horizon=horizon, lags=lags, windows=windows
    )
    split = features.time_split(dataset, test_fraction=test_fraction)
    columns = features.feature_columns(lags, windows)

    x_train, y_train = split.train[columns], split.train["target"]
    x_test, y_test = split.test[columns], split.test["target"]

    baseline = naive_persistence(split.test)

    linear = build_linear_model()
    linear.fit(x_train, y_train)
    linear_metrics = evaluate(y_test, linear.predict(x_test))

    forest = build_random_forest(rf_params)
    forest.fit(x_train, y_train)
    forest_metrics = evaluate(y_test, forest.predict(x_test))

    candidates = {
        "linear_regression": (linear, linear_metrics),
        "random_forest": (forest, forest_metrics),
    }
    best_name = min(candidates, key=lambda name: candidates[name][1]["rmse"])
    best_model, best_metrics = candidates[best_name]

    artifact = {
        "city": city,
        "model_name": best_name,
        "model": best_model,
        "feature_columns": columns,
        "horizon_hours": horizon,
        "target": features.TARGET_COLUMN,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "train_rows": int(len(split.train)),
        "test_rows": int(len(split.test)),
        "split": split.summary(),
        "metrics": best_metrics,
        "baseline_metrics": baseline,
        "all_models": {
            "linear_regression": linear_metrics,
            "random_forest": forest_metrics,
            "naive_persistence": baseline,
        },
        "top_features": _top_importances(best_model, columns),
    }

    model_path = Path(output_dir) / MODEL_FILENAME.format(city=city.replace(" ", "_"))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)

    logger.info(
        "%s: %s RMSE %.2f vs baseline %.2f (%.1f%% better)",
        city,
        best_name,
        best_metrics["rmse"],
        baseline["rmse"],
        improvement_pct(best_metrics["rmse"], baseline["rmse"]),
    )

    return {
        "city": city,
        "model_name": best_name,
        "model_file": model_path.name,
        "metrics": best_metrics,
        "baseline_metrics": baseline,
        "all_models": artifact["all_models"],
        "improvement_vs_baseline_pct": round(
            improvement_pct(best_metrics["rmse"], baseline["rmse"]), 1
        ),
        "top_features": artifact["top_features"],
        "train_rows": artifact["train_rows"],
        "test_rows": artifact["test_rows"],
        "split": artifact["split"],
        "horizon_hours": horizon,
        "trained_at": artifact["trained_at"],
    }


def train_all(
    connection: sqlite3.Connection | None = None,
    cities: Sequence[str] | None = None,
    *,
    output_dir: Path | str = config.MODELS_DIR,
    horizon: int = 1,
    test_fraction: float = config.TEST_FRACTION,
    rf_params: Mapping | None = None,
) -> dict:
    """Train every city and write models/metrics.json.

    A failure in one city is logged and skipped, so one broken city never
    blocks the whole nightly retrain (same robustness rule as Phase 1).
    """
    own_connection = connection is None
    conn = connection or db.connect()
    chosen = list(cities) if cities else list(config.CITIES)

    results: dict[str, dict] = {}
    failures: dict[str, str] = {}

    try:
        for city in chosen:
            try:
                results[city] = train_city(
                    conn,
                    city,
                    output_dir=output_dir,
                    horizon=horizon,
                    test_fraction=test_fraction,
                    rf_params=rf_params,
                )
            except Exception as exc:  # noqa: BLE001 - isolate one city's failure
                logger.error("%s: training failed - %s", city, exc)
                failures[city] = str(exc)
    finally:
        if own_connection:
            conn.close()

    if not results:
        raise TrainingError("no city trained successfully")

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "horizon_hours": horizon,
        "test_fraction": test_fraction,
        "target": features.TARGET_COLUMN,
        "feature_columns": features.feature_columns(),
        "ranking": [
            {
                "city": name,
                "model_name": info["model_name"],
                "mae": round(info["metrics"]["mae"], 2),
                "rmse": round(info["metrics"]["rmse"], 2),
                "baseline_mae": round(info["baseline_metrics"]["mae"], 2),
                "baseline_rmse": round(info["baseline_metrics"]["rmse"], 2),
                "improvement_pct": info["improvement_vs_baseline_pct"],
            }
            for name, info in sorted(
                results.items(), key=lambda item: item[1]["metrics"]["rmse"]
            )
        ],
        "cities": results,
        "failures": failures,
    }

    metrics_path = Path(output_dir) / METRICS_FILENAME
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("wrote %s", metrics_path)

    return payload


# --------------------------------------------------------------------------
# 4. Loading an artifact (Phase 5 dashboard uses this)
# --------------------------------------------------------------------------
def load_model(city: str, output_dir: Path | str = config.MODELS_DIR) -> dict:
    """Load a saved artifact, or raise a clear error if it was never trained."""
    path = Path(output_dir) / MODEL_FILENAME.format(city=city.replace(" ", "_"))
    if not path.is_file():
        raise TrainingError(f"no trained model for {city!r} at {path}")
    return joblib.load(path)


def predict(artifact: Mapping, frame: pd.DataFrame) -> np.ndarray:
    """Predict PM2.5 for rows of a feature frame using a saved artifact."""
    columns = artifact["feature_columns"]
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise TrainingError(f"prediction frame is missing: {', '.join(missing)}")
    return artifact["model"].predict(frame[columns])


def load_metrics(output_dir: Path | str = config.MODELS_DIR) -> dict:
    """Read models/metrics.json (empty dict if training has not run yet)."""
    path = Path(output_dir) / METRICS_FILENAME
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# 5. CLI
# --------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the PM2.5 forecasters.")
    parser.add_argument("--cities", nargs="*", default=None)
    parser.add_argument("--output-dir", default=str(config.MODELS_DIR))
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--db", default=str(config.DB_PATH))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    connection = db.connect(args.db)
    db.init_db(connection)
    try:
        payload = train_all(
            connection,
            cities=args.cities,
            output_dir=args.output_dir,
            horizon=args.horizon,
        )
    finally:
        connection.close()

    ranking = pd.DataFrame(payload["ranking"])

    print("\n=== FORECAST ACCURACY (untouched future window) ===")
    print(
        ranking.to_string(
            index=False,
            columns=[
                "city",
                "model_name",
                "mae",
                "rmse",
                "baseline_mae",
                "baseline_rmse",
                "improvement_pct",
            ],
            header=[
                "city",
                "best model",
                "MAE",
                "RMSE",
                "persist MAE",
                "persist RMSE",
                "better %",
            ],
        )
    )

    print("\n=== RANDOM FOREST: TOP FEATURES ===")
    for name in ranking["city"]:
        top = payload["cities"][name]["top_features"]
        if top:
            text = ", ".join(f"{item['feature']} ({item['importance']:.2f})" for item in top)
            print(f"{name:<10} {text}")

    if payload["failures"]:
        print("\n=== FAILED CITIES ===")
        for city, reason in payload["failures"].items():
            print(f"{city}: {reason}")

    print(f"\nArtifacts written to {Path(args.output_dir).resolve()}")
    print("Next: python -m pytest (the whole suite must stay green)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

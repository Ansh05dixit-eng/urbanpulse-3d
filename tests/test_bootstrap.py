"""Phase 6 tests - the cold-start contract of the hosted dashboard.

The deployed app has no database and no models: Git deliberately excludes both.
These tests pin down what happens in that empty container:

1. A committed seed CSV can rebuild SQLite, and the numbers survive the trip.
2. Seeding twice never duplicates rows (the loader is idempotent).
3. Missing model artifacts are trained; existing ones are not retrained.
4. A refresh that downloads nothing fails loudly instead of silently doing
   nothing, because "the dashboard looks stale" must have a visible cause.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from src import bootstrap, config, db, ingest, train

CITY = "Delhi"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def make_db(path: Path, hours: int = 40, city: str = CITY) -> None:
    """Create a database file with ``hours`` hourly rows for one city."""
    connection = db.connect(path)
    db.init_db(connection)
    ids = db.upsert_cities(connection)
    stamps = pd.date_range("2026-11-20T00:00:00Z", periods=hours, freq="h", tz="UTC")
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
                    ids[city],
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
    connection.close()


def seed_file(tmp_path: Path, hours: int = 40) -> Path:
    """Export a real seed CSV from a throwaway database."""
    database = tmp_path / "source.db"
    make_db(database, hours=hours)
    out = tmp_path / "seed_readings.csv"
    bootstrap.export_seed(db_path=database, out_path=out)
    return out


FAST_FOREST = {"n_estimators": 5, "n_jobs": 1}


# --------------------------------------------------------------------------
# 1. Exporting the committed snapshot
# --------------------------------------------------------------------------
def test_export_seed_writes_the_required_columns(tmp_path):
    database = tmp_path / "source.db"
    make_db(database, hours=40)
    out = tmp_path / "seed_readings.csv"

    summary = bootstrap.export_seed(db_path=database, out_path=out)

    frame = pd.read_csv(out)
    assert list(frame.columns) == bootstrap.SEED_COLUMNS
    assert summary["rows"] == 40
    assert summary["cities"] == 1
    assert len(frame) == 40


def test_exported_seed_reloads_into_an_empty_database(tmp_path):
    """The whole deployment story in one assertion."""
    seed = seed_file(tmp_path)

    connection = db.connect(tmp_path / "fresh.db")
    try:
        db.init_db(connection)
        stats = db.load_csv(connection, seed)
        assert stats["rows_inserted"] == 40
        assert stats["rows_rejected"] == 0
        assert db.count_rows(connection)["readings"] == 40
    finally:
        connection.close()


def test_export_seed_refuses_an_empty_database(tmp_path):
    empty = tmp_path / "empty.db"
    connection = db.connect(empty)
    db.init_db(connection)
    connection.close()

    with pytest.raises(bootstrap.BootstrapError, match="no readings"):
        bootstrap.export_seed(db_path=empty, out_path=tmp_path / "seed.csv")


def test_export_seed_needs_a_database_file(tmp_path):
    with pytest.raises(bootstrap.BootstrapError, match="no database"):
        bootstrap.export_seed(db_path=tmp_path / "missing.db", out_path=tmp_path / "s.csv")


# --------------------------------------------------------------------------
# 2. Seeding the database
# --------------------------------------------------------------------------
def test_ensure_database_seeds_an_empty_container(tmp_path):
    seed = seed_file(tmp_path)
    target = tmp_path / "hosted.db"

    report = bootstrap.ensure_database(db_path=target, seed_csv=seed)

    assert report["status"] == "seeded"
    assert report["readings"] == 40
    assert report["inserted"] == 40
    assert target.is_file()


def test_ensure_database_leaves_a_populated_database_alone(tmp_path):
    seed = seed_file(tmp_path)
    target = tmp_path / "hosted.db"
    bootstrap.ensure_database(db_path=target, seed_csv=seed)

    second = bootstrap.ensure_database(db_path=target, seed_csv=seed)

    assert second["status"] == "existing"
    assert second["readings"] == 40


def test_ensure_database_force_reloads_without_duplicates(tmp_path):
    seed = seed_file(tmp_path)
    target = tmp_path / "hosted.db"
    bootstrap.ensure_database(db_path=target, seed_csv=seed)

    forced = bootstrap.ensure_database(db_path=target, seed_csv=seed, force=True)

    assert forced["status"] == "seeded"
    assert forced["inserted"] == 0, "INSERT OR IGNORE is what stops duplicates"
    assert forced["readings"] == 40


def test_ensure_database_explains_a_missing_seed(tmp_path):
    with pytest.raises(bootstrap.BootstrapError, match="no seed file"):
        bootstrap.ensure_database(db_path=tmp_path / "hosted.db")


def test_ensure_database_heals_a_legacy_future_row(tmp_path):
    """A container that survived the ingestion fix must still self-heal.

    The populated-database path returns early without loading a CSV, so without
    an explicit prune an old database would keep its forecast hours forever.
    """
    database = tmp_path / "hosted.db"
    make_db(database, hours=40)
    seed = seed_file(tmp_path)

    connection = db.connect(database)
    try:
        ids = db.upsert_cities(connection)
        with connection:
            connection.execute(
                "INSERT INTO readings (city_id, observed_at, pm2_5) VALUES (?, ?, ?)",
                (ids[CITY], "2099-01-01T00:00:00Z", 999.0),
            )
    finally:
        connection.close()

    report = bootstrap.ensure_database(db_path=database, seed_csv=seed)

    assert report["status"] == "existing"
    assert report["pruned"] == 1
    assert report["readings"] == 40

    connection = db.connect(database)
    try:
        assert connection.execute(
            "SELECT COUNT(*) FROM readings WHERE observed_at > '2099-01-01T00:00:00Z'"
        ).fetchone()[0] == 0
    finally:
        connection.close()


# --------------------------------------------------------------------------
# 3. Training whatever is missing
# --------------------------------------------------------------------------
def test_ensure_models_trains_missing_artifacts(tmp_path):
    database = tmp_path / "hosted.db"
    make_db(database, hours=40)
    models_dir = tmp_path / "models"

    connection = db.connect(database)
    try:
        report = bootstrap.ensure_models(
            connection=connection,
            models_dir=models_dir,
            cities=[CITY],
            rf_params=FAST_FOREST,
        )
    finally:
        connection.close()

    assert report["status"] == "trained"
    assert report["cities"] == [CITY]
    assert (models_dir / "pm25_Delhi.joblib").is_file()
    assert (models_dir / train.METRICS_FILENAME).is_file()
    assert train.load_model(CITY, output_dir=models_dir)["city"] == CITY


def test_ensure_models_skips_when_artifacts_already_exist(tmp_path, monkeypatch):
    database = tmp_path / "hosted.db"
    make_db(database, hours=40)
    models_dir = tmp_path / "models"
    connection = db.connect(database)
    try:
        bootstrap.ensure_models(
            connection=connection, models_dir=models_dir, cities=[CITY], rf_params=FAST_FOREST
        )

        def explode(*args, **kwargs):
            raise AssertionError("a warm container must not retrain")

        monkeypatch.setattr(bootstrap.train, "train_all", explode)
        report = bootstrap.ensure_models(
            connection=connection, models_dir=models_dir, cities=[CITY]
        )
    finally:
        connection.close()

    assert report["status"] == "existing"


def test_ensure_ready_reports_both_halves(tmp_path):
    seed = seed_file(tmp_path)
    report = bootstrap.ensure_ready(
        db_path=tmp_path / "hosted.db",
        seed_csv=seed,
        models_dir=tmp_path / "models",
        cities=[CITY],
        rf_params=FAST_FOREST,
    )

    assert report["database"]["status"] == "seeded"
    assert report["models"]["status"] == "trained"
    assert report["models"]["cities"] == [CITY]


# --------------------------------------------------------------------------
# 4. Live refresh
# --------------------------------------------------------------------------
def synthetic_frame(rows: int = 40) -> pd.DataFrame:
    stamps = pd.date_range("2026-11-28T00:00:00Z", periods=rows, freq="h", tz="UTC")
    frame = pd.DataFrame(
        {
            "city": [CITY] * rows,
            "time": stamps,
            "pm2_5": [80.0 + index for index in range(rows)],
            "pm10": [120.0] * rows,
            "carbon_monoxide": [400.0] * rows,
            "nitrogen_dioxide": [30.0] * rows,
            "sulphur_dioxide": [8.0] * rows,
            "ozone": [60.0] * rows,
            "us_aqi": [150.0] * rows,
            "temperature_2m": [26.0] * rows,
            "relative_humidity_2m": [50.0] * rows,
            "wind_speed_10m": [7.0] * rows,
            "precipitation": [0.0] * rows,
            "surface_pressure": [1008.0] * rows,
        }
    )
    return frame


def test_refresh_raises_when_the_api_returns_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(
        bootstrap.ingest,
        "ingest_all",
        lambda cities=None, past_days=7: (
            pd.DataFrame(),
            [ingest.CityResult(city=CITY, error="HTTP 502")],
        ),
    )

    with pytest.raises(bootstrap.BootstrapError, match="HTTP 502"):
        bootstrap.refresh_from_api(db_path=tmp_path / "hosted.db", raw_csv=tmp_path / "raw.csv")


def test_refresh_loads_rows_and_retrains(tmp_path, monkeypatch):
    frame = synthetic_frame(40)
    monkeypatch.setattr(
        bootstrap.ingest,
        "ingest_all",
        lambda cities=None, past_days=7: (
            frame,
            [ingest.CityResult(city=CITY, rows=len(frame), frame=frame)],
        ),
    )
    monkeypatch.setattr(
        bootstrap.train,
        "train_all",
        lambda connection, cities=None, output_dir=None, rf_params=None: {
            "cities": {CITY: {}},
            "failures": {},
            "generated_at": "2026-11-29T00:00:00Z",
        },
    )

    report = bootstrap.refresh_from_api(
        db_path=tmp_path / "hosted.db", raw_csv=tmp_path / "raw.csv"
    )

    assert report["rows_downloaded"] == 40
    assert report["rows_inserted"] == 40
    assert report["readings"] == 40
    assert (tmp_path / "raw.csv").is_file()

    connection = sqlite3.connect(tmp_path / "hosted.db")
    try:
        assert connection.execute("SELECT COUNT(*) FROM readings").fetchone()[0] == 40
    finally:
        connection.close()


def test_cli_export_seed_writes_the_file(tmp_path, capsys):
    database = tmp_path / "source.db"
    make_db(database, hours=40)
    out = tmp_path / "seed_readings.csv"

    code = bootstrap.main(["--export-seed", "--db", str(database), "--seed", str(out)])

    assert code == 0
    assert out.is_file()
    assert "Commit this file" in capsys.readouterr().out


def test_seed_filename_matches_the_default_the_app_looks_for(tmp_path):
    assert bootstrap.SEED_FILENAME == "seed_readings.csv"
    assert (config.DATA_DIR / bootstrap.SEED_FILENAME).name == "seed_readings.csv"

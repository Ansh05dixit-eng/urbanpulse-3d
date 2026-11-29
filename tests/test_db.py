"""Phase 2 tests for src/db.py.

Every test runs against a throwaway database in pytest's ``tmp_path`` folder,
so your real data/urbanpulse.db is never touched.

Covers:
  * schema shape (tables, columns, UNIQUE constraint, index)
  * idempotent init + city upsert
  * loader: normalisation, deduplication, NaN -> NULL, bad input
  * every analytical query, including empty-database edge cases

Run:
    python -m pytest tests/test_db.py -v
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from src import config, db

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def write_csv(path, records, extra_columns=True):
    """Write a minimal Phase 1 shaped CSV from a list of dicts."""
    rows = []
    for record in records:
        row = {
            "city": record["city"],
            "time": record["time"],
            "latitude": config.CITIES.get(record["city"], {}).get("lat", 0.0),
            "longitude": config.CITIES.get(record["city"], {}).get("lon", 0.0),
        }
        for column in db.READING_COLUMNS:
            row[column] = record.get(column, 0.0)
        rows.append(row)

    frame = pd.DataFrame(rows)
    if not extra_columns:
        frame = frame[["city", *db.READING_COLUMNS]]
    frame.to_csv(path, index=False)
    return path


@pytest.fixture()
def connection(tmp_path):
    """A fresh, schema-initialised database for one test."""
    conn = db.connect(tmp_path / "test.db")
    db.init_db(conn)
    yield conn
    conn.close()


@pytest.fixture()
def loaded(connection, tmp_path):
    """Three Delhi hours and two Mumbai hours, already loaded."""
    csv_path = write_csv(
        tmp_path / "raw.csv",
        [
            {"city": "Delhi", "time": "2026-11-22T00:00:00Z", "pm2_5": 100.0, "us_aqi": 150.0, "wind_speed_10m": 1.0},
            {"city": "Delhi", "time": "2026-11-22T01:00:00Z", "pm2_5": 120.0, "us_aqi": 180.0, "wind_speed_10m": 3.0},
            {"city": "Delhi", "time": "2026-11-22T02:00:00Z", "pm2_5": 140.0, "us_aqi": 250.0, "wind_speed_10m": 12.0},
            {"city": "Mumbai", "time": "2026-11-22T00:00:00Z", "pm2_5": 60.0, "us_aqi": 90.0, "wind_speed_10m": 6.0},
            {"city": "Mumbai", "time": "2026-11-22T01:00:00Z", "pm2_5": 70.0, "us_aqi": 110.0, "wind_speed_10m": 7.0},
        ],
    )
    stats = db.load_csv(connection, csv_path)
    return connection, stats


# --------------------------------------------------------------------------
# 1. Schema
# --------------------------------------------------------------------------
def test_schema_creates_all_tables(connection):
    tables = {
        row["name"]
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    assert {"cities", "readings", "ingest_runs"} <= tables


def test_readings_has_expected_columns_and_unique_constraint(connection):
    columns = [row["name"] for row in connection.execute("PRAGMA table_info(readings)")]
    assert "city_id" in columns
    assert "observed_at" in columns
    assert "ingested_at" in columns
    for column in db.READING_COLUMNS:
        assert column in columns, f"readings is missing {column}"

    # The UNIQUE(city_id, observed_at) rule is what makes INSERT OR IGNORE dedupe.
    indexes = connection.execute("PRAGMA index_list(readings)").fetchall()
    unique_columns = []
    for index in indexes:
        if index["unique"]:
            info = connection.execute(f"PRAGMA index_info('{index['name']}')").fetchall()
            unique_columns.append([row["name"] for row in info])
    assert ["city_id", "observed_at"] in unique_columns


def test_time_series_index_exists(connection):
    names = {
        row["name"]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index'"
        )
    }
    assert "idx_readings_city_time" in names


def test_foreign_keys_are_enforced(connection):
    assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    with pytest.raises(Exception):
        # city_id 999 does not exist -> the FK must reject it
        connection.execute(
            "INSERT INTO readings (city_id, observed_at, pm2_5) VALUES (999, '2026-11-22T00:00:00Z', 1.0)"
        )


def test_init_db_is_idempotent(connection):
    db.init_db(connection)
    db.init_db(connection)
    assert db.count_rows(connection)["readings"] == 0


# --------------------------------------------------------------------------
# 2. Cities (dimension table)
# --------------------------------------------------------------------------
def test_upsert_cities_inserts_all_configured_cities(connection):
    ids = db.upsert_cities(connection)

    assert len(ids) == len(config.CITIES) == 6
    assert set(ids) == set(config.CITIES)
    assert len(set(ids.values())) == 6, "every city needs its own city_id"


def test_upsert_cities_twice_does_not_duplicate(connection):
    db.upsert_cities(connection)
    db.upsert_cities(connection)

    count = connection.execute("SELECT COUNT(*) FROM cities").fetchone()[0]
    assert count == 6


def test_upsert_cities_refreshes_coordinates(connection):
    moved = {"Delhi": {"lat": 28.7, "lon": 77.3, "state": "Delhi"}}
    db.upsert_cities(connection, moved)
    db.upsert_cities(connection, moved)

    row = connection.execute("SELECT latitude, longitude FROM cities WHERE name = 'Delhi'").fetchone()
    assert row["latitude"] == pytest.approx(28.7)
    assert row["longitude"] == pytest.approx(77.3)
    assert connection.execute("SELECT COUNT(*) FROM cities").fetchone()[0] == 1


# --------------------------------------------------------------------------
# 3. Loader: normalisation, dedupe, bad input
# --------------------------------------------------------------------------
def test_load_csv_inserts_rows_and_normalises_timestamps(connection, tmp_path):
    csv_path = write_csv(
        tmp_path / "raw.csv",
        [{"city": "Delhi", "time": "2026-11-22 00:00:00+00:00", "pm2_5": 99.5}],
    )
    stats = db.load_csv(connection, csv_path)

    assert stats["rows_read"] == 1
    assert stats["rows_inserted"] == 1
    stored = connection.execute("SELECT observed_at FROM readings").fetchone()["observed_at"]
    assert stored == "2026-11-22T00:00:00Z", "one canonical timestamp format only"


def test_load_csv_twice_deduplicates(loaded, tmp_path):
    connection, _ = loaded
    again = db.load_csv(connection, tmp_path / "raw.csv")

    assert again["rows_inserted"] == 0
    assert again["rows_ignored"] == 5
    assert db.count_rows(connection)["readings"] == 5


def test_duplicate_rows_inside_one_file_are_ignored(connection, tmp_path):
    duplicate_rows = [
        {"city": "Delhi", "time": "2026-11-22T00:00:00Z", "pm2_5": 100.0},
        {"city": "Delhi", "time": "2026-11-22T00:00:00Z", "pm2_5": 111.0},
    ]
    stats = db.load_csv(connection, write_csv(tmp_path / "dupes.csv", duplicate_rows))

    assert stats["rows_inserted"] == 1
    assert stats["rows_ignored"] == 1


def test_load_csv_rejects_unknown_city(connection, tmp_path):
    stats = db.load_csv(
        connection,
        write_csv(tmp_path / "bad.csv", [{"city": "Atlantis", "time": "2026-11-22T00:00:00Z"}]),
    )

    assert stats["rows_rejected"] == 1
    assert stats["rows_inserted"] == 0
    assert stats["unknown_cities"] == ["Atlantis"]
    assert db.count_rows(connection)["readings"] == 0


def test_load_csv_stores_blank_values_as_null(connection, tmp_path):
    csv_path = write_csv(
        tmp_path / "nulls.csv",
        [{"city": "Delhi", "time": "2026-11-22T00:00:00Z", "pm2_5": None, "us_aqi": 120.0}],
    )
    db.load_csv(connection, csv_path)

    row = connection.execute("SELECT pm2_5, us_aqi FROM readings").fetchone()
    assert row["pm2_5"] is None
    assert row["us_aqi"] == pytest.approx(120.0)


def test_load_csv_raises_when_columns_are_missing(connection, tmp_path):
    csv_path = write_csv(
        tmp_path / "broken.csv",
        [{"city": "Delhi", "time": "2026-11-22T00:00:00Z"}],
        extra_columns=False,
    )
    csv_path.write_text("city,time\nDelhi,2026-11-22T00:00:00Z\n", encoding="utf-8")

    with pytest.raises(db.DatabaseError, match="missing columns"):
        db.load_csv(connection, csv_path)

    assert db.count_rows(connection)["readings"] == 0, "a failed load must not half-write"


def test_load_csv_raises_on_missing_file(connection, tmp_path):
    with pytest.raises(db.DatabaseError, match="CSV not found"):
        db.load_csv(connection, tmp_path / "does_not_exist.csv")


def test_every_load_is_audited(loaded):
    connection, _ = loaded
    runs = connection.execute("SELECT status, rows_inserted FROM ingest_runs").fetchall()

    assert len(runs) == 1
    assert runs[0]["status"] == "ok"
    assert runs[0]["rows_inserted"] == 5


# --------------------------------------------------------------------------
# 4. Analytical queries
# --------------------------------------------------------------------------
def test_latest_snapshot_returns_one_row_per_city(loaded):
    connection, _ = loaded
    snapshot = db.get_latest_snapshot(connection)

    assert len(snapshot) == 2
    delhi = snapshot[snapshot["city"] == "Delhi"].iloc[0]
    assert delhi["pm2_5"] == pytest.approx(140.0), "must be the newest hour, not the first"
    assert snapshot["us_aqi"].is_monotonic_decreasing, "sorted worst city first"


def test_city_kpis_aggregate_correctly(loaded):
    connection, _ = loaded
    kpis = db.get_city_kpis(connection, threshold=200)
    delhi = kpis[kpis["city"] == "Delhi"].iloc[0]

    assert delhi["hours"] == 3
    assert delhi["avg_pm2_5"] == pytest.approx(120.0)
    assert delhi["max_pm2_5"] == pytest.approx(140.0)
    assert delhi["max_aqi"] == pytest.approx(250.0)
    # 1 of 3 Delhi hours is above 200 -> 33.3%
    assert delhi["pct_hours_above_threshold"] == pytest.approx(33.3)


def test_daily_summary_averages_per_day(loaded):
    connection, _ = loaded
    summary = db.get_daily_summary(connection, days=7)

    assert len(summary) == 2, "one row per city per day"
    delhi = summary[summary["city"] == "Delhi"].iloc[0]
    assert delhi["day"] == "2026-11-22"
    assert delhi["avg_pm2_5"] == pytest.approx(120.0)
    assert delhi["readings"] == 3


def test_rolling_average_uses_the_window_frame(connection, tmp_path):
    rows = [
        {"city": "Delhi", "time": f"2026-11-22T0{hour}:00:00Z", "pm2_5": value}
        for hour, value in enumerate([10.0, 20.0, 30.0, 40.0, 50.0])
    ]
    db.load_csv(connection, write_csv(tmp_path / "series.csv", rows))

    rolling = db.get_rolling_pm25(connection, "Delhi", window_hours=3)

    assert len(rolling) == 5
    assert rolling["rolling_avg"].iloc[0] == pytest.approx(10.0)
    assert rolling["rolling_avg"].iloc[1] == pytest.approx(15.0)   # (10+20)/2
    assert rolling["rolling_avg"].iloc[2] == pytest.approx(20.0)   # (10+20+30)/3
    assert rolling["rolling_avg"].iloc[4] == pytest.approx(40.0)   # (30+40+50)/3


def test_rolling_average_rejects_bad_window(loaded):
    connection, _ = loaded
    with pytest.raises(ValueError, match="window_hours"):
        db.get_rolling_pm25(connection, "Delhi", window_hours=0)


def test_hour_of_day_profile_buckets_by_clock_hour(loaded):
    connection, _ = loaded
    profile = db.get_hour_of_day_profile(connection, city="Delhi")

    assert list(profile["hour_of_day"]) == [0, 1, 2]
    assert profile["avg_pm2_5"].iloc[2] == pytest.approx(140.0)


def test_hour_of_day_profile_without_city_covers_everything(loaded):
    connection, _ = loaded
    profile = db.get_hour_of_day_profile(connection)

    assert list(profile["hour_of_day"]) == [0, 1, 2]
    # hour 0 = Delhi 100 + Mumbai 60 -> 80.0
    assert profile["avg_pm2_5"].iloc[0] == pytest.approx(80.0)
    assert profile["readings"].iloc[0] == 2


def test_wind_bands_show_pollution_dropping(loaded):
    connection, _ = loaded
    bands = db.get_wind_vs_pm25(connection, city="Delhi")

    labels = list(bands["wind_band"])
    assert labels == ["1: 0-2 calm", "2: 2-5 light", "4: 10+ windy"]
    values = dict(zip(bands["wind_band"], bands["avg_pm2_5"]))
    assert values["1: 0-2 calm"] == pytest.approx(100.0)
    assert values["4: 10+ windy"] == pytest.approx(140.0)


def test_alert_candidates_filters_by_latest_value(loaded):
    connection, _ = loaded
    alerts = db.get_alert_candidates(connection, threshold=200)

    assert list(alerts["city"]) == ["Delhi"], "only Delhi's newest hour (AQI 250) qualifies"
    assert alerts["us_aqi"].iloc[0] == pytest.approx(250.0)


def test_alert_candidates_empty_when_threshold_is_high(loaded):
    connection, _ = loaded
    assert db.get_alert_candidates(connection, threshold=500).empty


# --------------------------------------------------------------------------
# 5. Edge case: queries on an empty database
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "query_name",
    ["get_latest_snapshot", "get_city_kpis", "get_daily_summary", "get_hour_of_day_profile", "get_wind_vs_pm25", "get_alert_candidates"],
)
def test_queries_return_empty_frames_on_empty_db(connection, query_name):
    result = getattr(db, query_name)(connection)

    assert isinstance(result, pd.DataFrame)
    assert result.empty, "an empty database must produce an empty frame, not an exception"


def test_count_rows_on_empty_db(connection):
    assert db.count_rows(connection) == {"cities": 0, "readings": 0, "ingest_runs": 0}


# --------------------------------------------------------------------------
# 6. Self-healing: databases written before forecast hours were dropped
# --------------------------------------------------------------------------
NOW = datetime(2026, 11, 22, 1, 30, tzinfo=timezone.utc)


def insert_row(connection, stamp, city="Delhi", pm2_5=100.0):
    """Write one reading directly, bypassing the CSV loader (a legacy row)."""
    ids = db.upsert_cities(connection)
    with connection:
        connection.execute(
            "INSERT INTO readings (city_id, observed_at, pm2_5) VALUES (?, ?, ?)",
            (ids[city], stamp, pm2_5),
        )


def test_current_hour_iso_floors_the_clock():
    moment = datetime(2026, 11, 29, 15, 42, tzinfo=timezone.utc)
    assert db.current_hour_iso(moment) == "2026-11-29T15:00:00Z"


def test_current_hour_iso_treats_naive_input_as_utc():
    assert db.current_hour_iso(datetime(2026, 11, 29, 15, 42)) == "2026-11-29T15:00:00Z"


def test_prune_removes_only_rows_after_the_current_hour(connection):
    insert_row(connection, "2026-11-22T00:00:00Z")
    insert_row(connection, "2026-11-22T01:00:00Z")
    insert_row(connection, "2026-11-22T02:00:00Z")
    insert_row(connection, "2026-11-22T08:00:00Z")

    removed = db.prune_future_readings(connection, now=NOW)

    assert removed == 2
    stamps = [
        row["observed_at"]
        for row in connection.execute("SELECT observed_at FROM readings ORDER BY observed_at")
    ]
    assert stamps == ["2026-11-22T00:00:00Z", "2026-11-22T01:00:00Z"], (
        "the current hour survives; only later hours are forecasts"
    )


def test_prune_is_idempotent(connection):
    insert_row(connection, "2099-01-01T00:00:00Z")

    assert db.prune_future_readings(connection, now=NOW) == 1
    assert db.prune_future_readings(connection, now=NOW) == 0


def test_loader_heals_rows_left_by_an_older_pipeline(connection, tmp_path):
    """The cached Actions database case: future rows already in the file."""
    insert_row(connection, "2099-01-01T00:00:00Z")
    csv_path = write_csv(
        tmp_path / "old.csv",
        [{"city": "Delhi", "time": "2026-11-22T00:00:00Z", "pm2_5": 90.0}],
    )

    stats = db.load_csv(connection, csv_path)

    assert stats["rows_pruned"] == 1
    assert db.count_rows(connection)["readings"] == 1
    assert connection.execute(
        "SELECT COUNT(*) FROM readings WHERE observed_at = '2099-01-01T00:00:00Z'"
    ).fetchone()[0] == 0


def test_loader_prunes_future_rows_inside_the_csv(connection, tmp_path):
    csv_path = write_csv(
        tmp_path / "bad.csv",
        [
            {"city": "Delhi", "time": "2026-11-22T00:00:00Z", "pm2_5": 90.0},
            {"city": "Delhi", "time": "2099-01-01T00:00:00Z", "pm2_5": 95.0},
        ],
    )

    stats = db.load_csv(connection, csv_path)

    assert stats["rows_pruned"] == 1
    assert db.count_rows(connection)["readings"] == 1, "the forecast hour must not be stored"


def test_loader_reports_zero_pruned_for_clean_data(loaded):
    _, stats = loaded
    assert stats["rows_pruned"] == 0

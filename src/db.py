"""Phase 2 - SQLite storage: schema, loader and analytical queries.

WHY THIS FILE EXISTS
--------------------
The CSV from Phase 1 is a transport format, not a database: loading it twice
would duplicate rows, and answering "what was Delhi's average PM2.5 at 8 AM
last week?" means scanning the whole file. SQLite fixes both problems:

  * NORMALISATION - city name/state/coordinates live once in ``cities``;
    every hourly measurement points at it through ``city_id``.
  * DEDUPLICATION  - ``UNIQUE (city_id, observed_at)`` plus
    ``INSERT OR IGNORE`` makes re-running the pipeline safe (idempotent).
  * ANALYTICS      - window functions (ROW_NUMBER, AVG ... OVER) answer the
    questions the dashboard needs in one query instead of Python loops.
  * AUDIT          - ``ingest_runs`` records what each run did, so Phase 4
    can prove the cron job actually ran.

The database file is recreated by the pipeline, so it is git-ignored.

Run it:
    python -m src.db --csv data/raw_air_quality.csv    # load + print report
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

from src import config

logger = logging.getLogger(__name__)

# The measurement columns, in the same order they appear in the Phase 1 CSV.
READING_COLUMNS = [
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
    "us_aqi",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "precipitation",
    "surface_pressure",
]

# A CSV must contain at least these columns to be loadable.
REQUIRED_CSV_COLUMNS = ["city", "time", *READING_COLUMNS]

# --------------------------------------------------------------------------
# Schema. IF NOT EXISTS makes init_db() safe to call on every run.
# --------------------------------------------------------------------------
SCHEMA_SQL = """
-- One row per city we track: the "dimension" table.
CREATE TABLE IF NOT EXISTS cities (
    city_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT    NOT NULL UNIQUE,
    state      TEXT    NOT NULL,
    latitude   REAL    NOT NULL,
    longitude  REAL    NOT NULL
);

-- One row per city per hour: the "fact" table.
-- UNIQUE(city_id, observed_at) is the deduplication rule: the same city at the
-- same hour can only ever exist once, no matter how often the job runs.
CREATE TABLE IF NOT EXISTS readings (
    reading_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    city_id               INTEGER NOT NULL REFERENCES cities(city_id) ON DELETE CASCADE,
    observed_at           TEXT    NOT NULL,   -- ISO-8601 UTC, e.g. 2026-11-22T05:00:00Z
    pm2_5                 REAL,
    pm10                  REAL,
    carbon_monoxide       REAL,
    nitrogen_dioxide      REAL,
    sulphur_dioxide       REAL,
    ozone                 REAL,
    us_aqi                REAL,
    temperature_2m        REAL,
    relative_humidity_2m  REAL,
    wind_speed_10m        REAL,
    precipitation         REAL,
    surface_pressure      REAL,
    ingested_at           TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    UNIQUE (city_id, observed_at)
);

-- Index for the time-series queries: "all rows of one city, newest first".
CREATE INDEX IF NOT EXISTS idx_readings_city_time
    ON readings (city_id, observed_at DESC);

-- Alert log: one row per city per alert attempt. Phase 4 uses it to avoid
-- emailing the same city every 6 hours while it stays polluted.
CREATE TABLE IF NOT EXISTS alerts_sent (
    alert_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    city        TEXT    NOT NULL,          -- denormalised on purpose: an audit log
    observed_at TEXT    NOT NULL,          -- reading that triggered the alert
    aqi         REAL    NOT NULL,
    pm2_5       REAL,
    sent_at     TEXT    NOT NULL,
    status      TEXT    NOT NULL,          -- sent | failed
    message_id  TEXT,                      -- email Message-ID, for tracing
    note        TEXT
);

CREATE INDEX IF NOT EXISTS idx_alerts_city_sent
    ON alerts_sent (city, sent_at DESC);

-- Audit trail: one row per load attempt (Phase 4 reads this to alert on failures).
CREATE TABLE IF NOT EXISTS ingest_runs (
    run_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at    TEXT NOT NULL,
    finished_at   TEXT NOT NULL,
    source_file   TEXT,
    rows_read     INTEGER NOT NULL DEFAULT 0,
    rows_inserted INTEGER NOT NULL DEFAULT 0,
    rows_ignored  INTEGER NOT NULL DEFAULT 0,
    rows_rejected INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL DEFAULT 'ok',
    note          TEXT
);
"""


class DatabaseError(RuntimeError):
    """Raised when the database cannot be opened, loaded or queried."""


# --------------------------------------------------------------------------
# 1. Connection + schema
# --------------------------------------------------------------------------
def connect(db_path: Path | str = config.DB_PATH) -> sqlite3.Connection:
    """Open (and create if needed) the SQLite database.

    * ``row_factory = sqlite3.Row`` lets us read columns by name
      (``row["pm2_5"]``) instead of by fragile numeric position.
    * ``PRAGMA foreign_keys = ON`` makes SQLite enforce the city_id link.
      SQLite leaves this OFF by default - a classic production surprise.
    * WAL journal mode lets the dashboard read while the cron job writes.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    return connection


def init_db(connection: sqlite3.Connection) -> None:
    """Create every table and index. Idempotent: call it as often as you like."""
    connection.executescript(SCHEMA_SQL)
    connection.commit()


# --------------------------------------------------------------------------
# 2. Loading data
# --------------------------------------------------------------------------
def upsert_cities(
    connection: sqlite3.Connection,
    cities: Mapping[str, dict] | None = None,
) -> dict[str, int]:
    """Insert the six configured cities and return ``{name: city_id}``.

    ``ON CONFLICT(name) DO UPDATE`` is an upsert: the first run inserts, later
    runs refresh coordinates/state if config.py changed. No duplicates ever.
    """
    mapping = cities if cities is not None else config.CITIES
    rows = [
        (name, meta["state"], float(meta["lat"]), float(meta["lon"]))
        for name, meta in mapping.items()
    ]
    with connection:
        connection.executemany(
            """
            INSERT INTO cities (name, state, latitude, longitude)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                state     = excluded.state,
                latitude  = excluded.latitude,
                longitude = excluded.longitude
            """,
            rows,
        )
    return {
        row["name"]: row["city_id"]
        for row in connection.execute("SELECT city_id, name FROM cities")
    }


def to_utc_iso(value) -> str | None:
    """Normalise any timestamp-ish value to ``YYYY-MM-DDTHH:MM:SSZ``.

    Having exactly one string format is what makes the UNIQUE constraint and
    the string comparisons in SQL reliable. Returns None if unparseable.
    """
    stamp = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(stamp):
        return None
    return stamp.strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean_number(value) -> float | None:
    """CSV blanks arrive as NaN; SQLite needs a real NULL instead."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_csv(
    connection: sqlite3.Connection,
    csv_path: Path | str,
    *,
    cities: Mapping[str, dict] | None = None,
    source_label: str | None = None,
) -> dict:
    """Load a Phase 1 CSV into SQLite, skipping rows that already exist.

    Returns a stats dict:
        rows_read, rows_inserted, rows_ignored, rows_rejected, unknown_cities

    ``rows_ignored`` is not an error - it is the deduplication working. That is
    why the GitHub Action can run every 6 hours over overlapping windows
    (7 past days each time) without inflating the table.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise DatabaseError(f"CSV not found: {path}")

    frame = pd.read_csv(path)
    missing = [column for column in REQUIRED_CSV_COLUMNS if column not in frame.columns]
    if missing:
        raise DatabaseError(f"{path.name} is missing columns: {', '.join(missing)}")

    city_ids = upsert_cities(connection, cities)

    started_at = _now_iso()
    placeholders = ", ".join(["?"] * (len(READING_COLUMNS) + 2))
    insert_sql = (
        f"INSERT OR IGNORE INTO readings (city_id, observed_at, "
        f"{', '.join(READING_COLUMNS)}) VALUES ({placeholders})"
    )

    rows: list[tuple] = []
    rejected = 0
    unknown_cities: set[str] = set()

    for record in frame.itertuples(index=False):
        city = str(getattr(record, "city")).strip()
        city_id = city_ids.get(city)
        observed_at = to_utc_iso(getattr(record, "time"))

        if city_id is None:
            unknown_cities.add(city)
            rejected += 1
            continue
        if observed_at is None:
            rejected += 1
            continue

        values = [_clean_number(getattr(record, column)) for column in READING_COLUMNS]
        rows.append((city_id, observed_at, *values))

    try:
        changes_before = connection.total_changes
        with connection:                      # one transaction: all rows or none
            connection.executemany(insert_sql, rows)
        inserted = connection.total_changes - changes_before
    except sqlite3.Error as exc:
        _log_run(
            connection,
            started_at=started_at,
            source_file=source_label or path.name,
            rows_read=len(frame),
            inserted=0,
            ignored=0,
            rejected=rejected,
            status="failed",
            note=str(exc)[:200],
        )
        raise DatabaseError(f"loading {path.name} failed: {exc}") from exc

    # Self-healing step: a database from an older pipeline (or the cached copy
    # the GitHub Action restores) may still hold forecast hours. Drop them now,
    # whether they came from the CSV just loaded or were already stored.
    pruned = prune_future_readings(connection)

    stats = {
        "rows_read": int(len(frame)),
        "rows_inserted": int(inserted),
        "rows_ignored": int(len(rows) - inserted),
        "rows_rejected": int(rejected),
        "rows_pruned": pruned,
        "unknown_cities": sorted(unknown_cities),
    }

    _log_run(
        connection,
        started_at=started_at,
        source_file=source_label or path.name,
        rows_read=stats["rows_read"],
        inserted=stats["rows_inserted"],
        ignored=stats["rows_ignored"],
        rejected=stats["rows_rejected"],
        status="ok",
        note=(", ".join(stats["unknown_cities"])[:200] or None),
    )

    logger.info(
        "%s: read %d, inserted %d, ignored %d, rejected %d, pruned %d",
        path.name,
        stats["rows_read"],
        stats["rows_inserted"],
        stats["rows_ignored"],
        stats["rows_rejected"],
        stats["rows_pruned"],
    )
    return stats


def utc_now_iso() -> str:
    """Current UTC time in the one canonical string format used everywhere."""
    return pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


# Kept as a private alias so existing calls read naturally.
_now_iso = utc_now_iso


def current_hour_iso(now=None) -> str:
    """Canonical timestamp for the current hour: the observation cutoff.

    Row timestamps are stored as ``YYYY-MM-DDTHH:MM:SSZ``, so a plain string
    comparison against this value is also a chronological comparison.
    """
    moment = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if moment.tzinfo is None:
        moment = moment.tz_localize("UTC")
    return moment.tz_convert("UTC").floor("h").strftime("%Y-%m-%dT%H:%M:%SZ")


def prune_future_readings(connection: sqlite3.Connection, *, now=None) -> int:
    """Delete rows stamped after the current hour; return how many were removed.

    WHY THIS EXISTS: the ingestion layer now drops Open-Meteo forecast hours,
    but databases written *before* that fix still hold them - including the copy
    the GitHub Action restores from its Actions cache, which is never rebuilt
    from scratch. Running this on every load makes such a database heal itself
    on the next pipeline run, so no manual migration, cache purge or SQL is
    needed.

    It lives in the loader (not only in ingestion) on purpose: every writer and
    every cold start already calls ``load_csv`` or ``ensure_database``, so
    there is exactly one place that can be missed - and it is this one.
    """
    cutoff = current_hour_iso(now)
    with connection:
        cursor = connection.execute(
            "DELETE FROM readings WHERE observed_at > ?", (cutoff,)
        )
    removed = max(int(cursor.rowcount), 0)
    if removed:
        logger.info("pruned %d forecast row(s) stamped after %s", removed, cutoff)
    return removed


def _log_run(
    connection: sqlite3.Connection,
    *,
    started_at: str,
    source_file: str,
    rows_read: int,
    inserted: int,
    ignored: int,
    rejected: int,
    status: str,
    note: str | None,
) -> None:
    with connection:
        connection.execute(
            """
            INSERT INTO ingest_runs (
                started_at, finished_at, source_file, rows_read,
                rows_inserted, rows_ignored, rows_rejected, status, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                started_at, _now_iso(), source_file, rows_read,
                inserted, ignored, rejected, status, note,
            ),
        )


# --------------------------------------------------------------------------
# 3. Analytical queries (these feed the Phase 5 dashboard)
# --------------------------------------------------------------------------
def _read(connection: sqlite3.Connection, sql: str, params: Sequence = ()) -> pd.DataFrame:
    """Run a SELECT and return a DataFrame (empty result -> empty DataFrame)."""
    return pd.read_sql_query(sql, connection, params=tuple(params))


def count_rows(connection: sqlite3.Connection) -> dict:
    """Row counts for the CLI/health checks."""
    return {
        "cities": connection.execute("SELECT COUNT(*) FROM cities").fetchone()[0],
        "readings": connection.execute("SELECT COUNT(*) FROM readings").fetchone()[0],
        "ingest_runs": connection.execute("SELECT COUNT(*) FROM ingest_runs").fetchone()[0],
    }


def get_latest_snapshot(connection: sqlite3.Connection) -> pd.DataFrame:
    """Newest reading per city - the numbers on the 3D map right now.

    ROW_NUMBER() OVER (PARTITION BY city_id ORDER BY observed_at DESC) numbers
    each city's rows newest-first, so ``rn = 1`` is simply "the latest".
    Doing this in SQL avoids loading every stored row to show 6 numbers.
    """
    return _read(
        connection,
        """
        WITH ranked AS (
            SELECT
                c.name AS city,
                c.latitude,
                c.longitude,
                r.observed_at,
                r.pm2_5,
                r.pm10,
                r.us_aqi,
                r.temperature_2m,
                r.relative_humidity_2m,
                r.wind_speed_10m,
                ROW_NUMBER() OVER (
                    PARTITION BY r.city_id ORDER BY r.observed_at DESC
                ) AS row_number
            FROM readings r
            JOIN cities c ON c.city_id = r.city_id
        )
        SELECT city, latitude, longitude, observed_at, pm2_5, pm10, us_aqi,
               temperature_2m, relative_humidity_2m, wind_speed_10m
        FROM ranked
        WHERE row_number = 1
        ORDER BY us_aqi DESC
        """,
    )


def get_city_kpis(
    connection: sqlite3.Connection,
    threshold: float = config.ALERT_AQI_THRESHOLD,
) -> pd.DataFrame:
    """Per-city headline metrics for the KPI cards.

    ``pct_hours_above_threshold`` is computed with SUM(CASE WHEN ...) / COUNT(*)
    - the portable SQL way to write "percentage of rows matching a condition".
    """
    return _read(
        connection,
        """
        SELECT
            c.name AS city,
            COUNT(*)                                             AS hours,
            ROUND(AVG(r.pm2_5), 1)                               AS avg_pm2_5,
            ROUND(MAX(r.pm2_5), 1)                               AS max_pm2_5,
            ROUND(AVG(r.us_aqi), 0)                              AS avg_aqi,
            ROUND(MAX(r.us_aqi), 0)                              AS max_aqi,
            ROUND(100.0 * SUM(CASE WHEN r.us_aqi > ? THEN 1 ELSE 0 END)
                  / COUNT(*), 1)                                  AS pct_hours_above_threshold
        FROM readings r
        JOIN cities c ON c.city_id = r.city_id
        WHERE r.us_aqi IS NOT NULL AND r.pm2_5 IS NOT NULL
        GROUP BY c.name
        ORDER BY avg_aqi DESC
        """,
        (threshold,),
    )


def get_daily_summary(connection: sqlite3.Connection, days: int = 7) -> pd.DataFrame:
    """Per city per day averages over the last ``days`` days of stored data.

    The cutoff is relative to the newest row in the database, not to "now", so
    the query still works when you open the project a week after the last run.
    """
    latest = connection.execute("SELECT MAX(observed_at) AS latest FROM readings").fetchone()
    if latest is None or latest["latest"] is None:
        return _read(
            connection,
            """SELECT c.name AS city, date(r.observed_at) AS day, 0.0 AS avg_pm2_5,
                      0.0 AS max_pm2_5, 0.0 AS avg_aqi, 0 AS readings
               FROM readings r JOIN cities c ON c.city_id = r.city_id WHERE 1 = 0""",
        )

    cutoff = (
        pd.Timestamp(latest["latest"]) - pd.Timedelta(days=days)
    ).strftime("%Y-%m-%dT%H:%M:%SZ")

    return _read(
        connection,
        """
        SELECT
            c.name                      AS city,
            date(r.observed_at)         AS day,
            ROUND(AVG(r.pm2_5), 1)      AS avg_pm2_5,
            ROUND(MAX(r.pm2_5), 1)      AS max_pm2_5,
            ROUND(AVG(r.us_aqi), 0)     AS avg_aqi,
            COUNT(*)                    AS readings
        FROM readings r
        JOIN cities c ON c.city_id = r.city_id
        WHERE r.observed_at >= ?
        GROUP BY c.name, date(r.observed_at)
        ORDER BY day, city
        """,
        (cutoff,),
    )


def get_rolling_pm25(
    connection: sqlite3.Connection,
    city: str,
    window_hours: int = 24,
) -> pd.DataFrame:
    """Hourly PM2.5 with a trailing rolling average for one city.

    ``ROWS BETWEEN ? PRECEDING AND CURRENT ROW`` is the window frame: each row
    averages itself plus the previous (window_hours - 1) rows. This smooths the
    day/night spikes the Phase 3 model has to learn.
    """
    if window_hours < 1:
        raise ValueError("window_hours must be at least 1")

    return _read(
        connection,
        """
        SELECT
            r.observed_at,
            r.pm2_5,
            ROUND(
                AVG(r.pm2_5) OVER (
                    ORDER BY r.observed_at
                    ROWS BETWEEN ? PRECEDING AND CURRENT ROW
                ), 1
            ) AS rolling_avg
        FROM readings r
        JOIN cities c ON c.city_id = r.city_id
        WHERE c.name = ?
        ORDER BY r.observed_at
        """,
        (window_hours - 1, city),
    )


def get_hour_of_day_profile(
    connection: sqlite3.Connection,
    city: str | None = None,
) -> pd.DataFrame:
    """Average PM2.5 by hour of day (0-23) - the traffic/evening-peak curve."""
    return _read(
        connection,
        """
        SELECT
            CAST(strftime('%H', r.observed_at) AS INTEGER) AS hour_of_day,
            ROUND(AVG(r.pm2_5), 1)                         AS avg_pm2_5,
            COUNT(*)                                       AS readings
        FROM readings r
        JOIN cities c ON c.city_id = r.city_id
        WHERE (? IS NULL OR c.name = ?)
        GROUP BY hour_of_day
        ORDER BY hour_of_day
        """,
        (city, city),
    )


def get_wind_vs_pm25(
    connection: sqlite3.Connection,
    city: str | None = None,
) -> pd.DataFrame:
    """PM2.5 grouped by wind-speed band - the "wind cleans the air" evidence.

    Calm air lets pollution accumulate; strong wind disperses it. The dashboard
    plots this as one axis of the 3D weather-vs-pollution view.
    """
    return _read(
        connection,
        """
        SELECT
            CASE
                WHEN r.wind_speed_10m < 2  THEN '1: 0-2 calm'
                WHEN r.wind_speed_10m < 5  THEN '2: 2-5 light'
                WHEN r.wind_speed_10m < 10 THEN '3: 5-10 breeze'
                ELSE '4: 10+ windy'
            END                     AS wind_band,
            ROUND(AVG(r.pm2_5), 1)  AS avg_pm2_5,
            COUNT(*)                AS readings
        FROM readings r
        JOIN cities c ON c.city_id = r.city_id
        WHERE r.wind_speed_10m IS NOT NULL
          AND r.pm2_5 IS NOT NULL
          AND (? IS NULL OR c.name = ?)
        GROUP BY wind_band
        ORDER BY wind_band
        """,
        (city, city),
    )


def get_recent_readings(
    connection: sqlite3.Connection,
    hours: int = 72,
) -> pd.DataFrame:
    """The last ``hours`` hours of every city - the 3D weather cloud.

    The Phase 5 scatter plot needs many points (one per city per hour) rather
    than six snapshots, otherwise "wind x humidity x PM2.5" is just six dots.
    The cutoff is relative to the newest stored reading, so the chart still
    works when the project is opened days after the last cron run.
    """
    if hours < 1:
        raise ValueError("hours must be at least 1")

    latest = connection.execute("SELECT MAX(observed_at) AS latest FROM readings").fetchone()
    if latest is None or latest["latest"] is None:
        return _read(
            connection,
            """SELECT c.name AS city, r.observed_at, r.pm2_5, r.us_aqi,
                      r.wind_speed_10m, r.relative_humidity_2m, r.temperature_2m
               FROM readings r JOIN cities c ON c.city_id = r.city_id WHERE 1 = 0""",
        )

    cutoff = (
        pd.Timestamp(latest["latest"]) - pd.Timedelta(hours=int(hours))
    ).strftime("%Y-%m-%dT%H:%M:%SZ")

    return _read(
        connection,
        """
        SELECT
            c.name                 AS city,
            r.observed_at,
            r.pm2_5,
            r.us_aqi,
            r.wind_speed_10m,
            r.relative_humidity_2m,
            r.temperature_2m
        FROM readings r
        JOIN cities c ON c.city_id = r.city_id
        WHERE r.observed_at >= ?
          AND r.pm2_5 IS NOT NULL
          AND r.wind_speed_10m IS NOT NULL
          AND r.relative_humidity_2m IS NOT NULL
        ORDER BY r.observed_at, c.name
        """,
        (cutoff,),
    )


def get_alert_candidates(
    connection: sqlite3.Connection,
    threshold: float = config.ALERT_AQI_THRESHOLD,
) -> pd.DataFrame:
    """Cities whose newest AQI is above the alert threshold (Phase 4 input)."""
    return _read(
        connection,
        """
        WITH ranked AS (
            SELECT c.name AS city, r.observed_at, r.us_aqi, r.pm2_5,
                   ROW_NUMBER() OVER (
                       PARTITION BY r.city_id ORDER BY r.observed_at DESC
                   ) AS row_number
            FROM readings r
            JOIN cities c ON c.city_id = r.city_id
        )
        SELECT city, observed_at, us_aqi, pm2_5
        FROM ranked
        WHERE row_number = 1 AND us_aqi IS NOT NULL AND us_aqi > ?
        ORDER BY us_aqi DESC
        """,
        (threshold,),
    )


# --------------------------------------------------------------------------
# 4. Alert log (Phase 4)
# --------------------------------------------------------------------------
def record_alert(
    connection: sqlite3.Connection,
    *,
    city: str,
    observed_at: str,
    aqi: float,
    pm2_5: float | None,
    status: str,
    message_id: str | None = None,
    note: str | None = None,
    sent_at: str | None = None,
) -> int:
    """Write one alert attempt to the log and return its id.

    ``status`` is 'sent' for a real email delivery and 'failed' when the
    API refused it. Dry runs are never written, so testing can never create a
    false cooldown for the next real run.
    """
    with connection:
        cursor = connection.execute(
            """
            INSERT INTO alerts_sent
                (city, observed_at, aqi, pm2_5, sent_at, status, message_id, note)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                city, observed_at, float(aqi), None if pm2_5 is None else float(pm2_5),
                sent_at or utc_now_iso(), status, message_id, note,
            ),
        )
    return int(cursor.lastrowid)


def get_last_alert(
    connection: sqlite3.Connection,
    city: str,
    *,
    since: str | None = None,
    statuses: Sequence[str] = ("sent",),
) -> sqlite3.Row | None:
    """Most recent logged alert for one city, optionally only after ``since``.

    Only rows with a status in ``statuses`` count. The default 'sent' means a
    failed delivery never blocks the next attempt.
    """
    placeholders = ", ".join(["?"] * len(statuses))
    sql = f"SELECT * FROM alerts_sent WHERE city = ? AND status IN ({placeholders})"
    params: list = [city, *statuses]
    if since is not None:
        sql += " AND sent_at >= ?"
        params.append(since)
    sql += " ORDER BY sent_at DESC, alert_id DESC LIMIT 1"
    return connection.execute(sql, params).fetchone()


# --------------------------------------------------------------------------
# 5. Command line entry point
# --------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    """Create the schema, load the CSV, then print the analytics report."""
    parser = argparse.ArgumentParser(description="Load the ingestion CSV into SQLite.")
    parser.add_argument("--csv", default=str(config.DATA_DIR / "raw_air_quality.csv"))
    parser.add_argument("--db", default=str(config.DB_PATH))
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    connection = connect(args.db)
    try:
        init_db(connection)
        stats = load_csv(connection, args.csv)
        counts = count_rows(connection)

        print("\n=== LOAD RESULT ===")
        print(f"csv rows read     : {stats['rows_read']}")
        print(f"rows inserted     : {stats['rows_inserted']}")
        print(f"rows ignored      : {stats['rows_ignored']}  (duplicates - expected)")
        print(f"rows rejected     : {stats['rows_rejected']}")
        print(f"rows pruned       : {stats['rows_pruned']}  (forecast hours after now)")
        if stats["unknown_cities"]:
            print(f"unknown cities    : {', '.join(stats['unknown_cities'])}")
        print(f"db now holds      : {counts['readings']} readings for {counts['cities']} cities")

        print("\n=== CITY KPIs ===")
        print(get_city_kpis(connection).to_string(index=False))

        print("\n=== LATEST SNAPSHOT ===")
        print(get_latest_snapshot(connection).to_string(index=False))

        print(f"\n=== DAILY SUMMARY (last {args.days} days) ===")
        print(get_daily_summary(connection, days=args.days).to_string(index=False))

        print("\n=== HOUR-OF-DAY PROFILE (Delhi) ===")
        print(get_hour_of_day_profile(connection, city="Delhi").to_string(index=False))

        print("\n=== WIND VS PM2.5 (Delhi) ===")
        print(get_wind_vs_pm25(connection, city="Delhi").to_string(index=False))

        print("\n=== ALERT CANDIDATES ===")
        alerts = get_alert_candidates(connection)
        print(alerts.to_string(index=False) if not alerts.empty else "none above threshold")
    finally:
        connection.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

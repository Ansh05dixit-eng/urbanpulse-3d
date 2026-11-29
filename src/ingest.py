"""Phase 1 - live ingestion from the Open-Meteo APIs.

WHY THIS FILE EXISTS
--------------------
A dashboard is only as trustworthy as the data feeding it. This module is the
single front door for that data: it downloads hourly air quality + weather for
every configured Indian city, retries transient network failures, validates the
payload and repairs short gaps - then hands a clean DataFrame to Phase 2.

Both endpoints are free and need NO API key:
    air quality : https://air-quality-api.open-meteo.com/v1/air-quality
    weather     : https://api.open-meteo.com/v1/forecast

DESIGN RULES (the ones interviewers ask about)
----------------------------------------------
1. One failed city must never kill the whole run  -> ingest_all() isolates errors.
2. Only transient errors are retried             -> 4xx fails fast, 5xx/timeouts retry.
3. Backoff doubles each attempt                  -> 2s, 4s, 8s (never hammer a free API).
4. Bad values become missing, never fake data     -> PHYSICAL RANGES in config.py.
5. Every repair is counted and reported           -> the "missing report" dict.
6. Forecast hours never become measurements       -> drop_future_rows() cuts
   the payload at the current hour, so "latest" and the alerts only ever see
   observed air quality, never tomorrow's prediction.

Run it manually:
    python -m src.ingest                       # all six cities
    python -m src.ingest --cities Delhi Pune   # just two
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd
import requests

from src import config

logger = logging.getLogger(__name__)

# HTTP codes worth retrying. 4xx (except 429 "too many requests") means the
# request itself is wrong - sending it again would just fail again.
RETRYABLE_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}

# How many consecutive missing hours we are willing to fill by interpolation.
# A 2-hour sensor dropout is noise; a 20-hour hole is not something to invent.
MAX_INTERPOLATED_GAP = 3

# The column we cannot train without. Rows missing it are dropped.
TARGET_COLUMN = "pm2_5"


class IngestError(RuntimeError):
    """Raised when data cannot be downloaded or does not have the expected shape."""


# --------------------------------------------------------------------------
# 1. HTTP layer with retry + exponential backoff
# --------------------------------------------------------------------------
def fetch_json(
    url: str,
    params: dict,
    *,
    session: requests.Session | None = None,
    max_retries: int = config.MAX_RETRIES,
    timeout: float = config.REQUEST_TIMEOUT,
    backoff: float = config.RETRY_BACKOFF,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """GET ``url`` and return the decoded JSON object.

    Retries up to ``max_retries`` times for network errors, timeouts, 429 and
    5xx responses. Waits ``backoff`` seconds before the 2nd attempt, then
    doubles it (2s -> 4s -> 8s with the defaults).

    Raises IngestError when every attempt fails, or immediately when the API
    answers with a client error (400/404...) or an explicit error payload.

    The ``session`` and ``sleep`` parameters exist so tests can run instantly
    and offline by injecting fakes - that is dependency injection, a habit
    worth having.
    """
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1")

    http = session if session is not None else requests.Session()
    last_error = "no attempt was made"

    for attempt in range(1, max_retries + 1):
        try:
            response = http.get(url, params=params, timeout=timeout)
        except requests.Timeout:
            last_error = f"timeout after {timeout}s"
        except requests.RequestException as exc:
            # DNS failure, connection reset, TLS problem...
            last_error = f"{type(exc).__name__}: {exc}"
        else:
            if response.status_code == 200:
                try:
                    payload = response.json()
                except ValueError:
                    last_error = "response body was not valid JSON"
                else:
                    if not isinstance(payload, dict):
                        last_error = "response JSON was not an object"
                    elif payload.get("error"):
                        # Open-Meteo answers 200 with {"error": true, "reason": ...}
                        raise IngestError(f"API rejected the request: {payload.get('reason', 'no reason given')}")
                    else:
                        return payload
            elif response.status_code in RETRYABLE_STATUS_CODES:
                last_error = f"HTTP {response.status_code}"
            else:
                raise IngestError(
                    f"HTTP {response.status_code} from {url}: {_reason_text(response)}"
                )

        if attempt < max_retries:
            delay = backoff * (2 ** (attempt - 1))
            logger.warning(
                "attempt %d/%d failed (%s); retrying in %.1fs",
                attempt, max_retries, last_error, delay,
            )
            sleep(delay)

    raise IngestError(f"gave up after {max_retries} attempts; last error: {last_error}")


def _reason_text(response) -> str:
    """Best-effort extraction of the human-readable reason from an error body."""
    try:
        body = response.json()
    except ValueError:
        return (getattr(response, "text", "") or "")[:200]
    if isinstance(body, dict):
        return str(body.get("reason") or body)[:200]
    return str(body)[:200]


# --------------------------------------------------------------------------
# 2. Payload -> DataFrame
# --------------------------------------------------------------------------
def parse_hourly(payload: dict, variables: Sequence[str], *, source: str = "api") -> pd.DataFrame:
    """Turn an Open-Meteo payload into a tidy DataFrame of hourly rows.

    Open-Meteo nests everything under ``payload["hourly"]``:
        {"hourly": {"time": [...], "pm2_5": [...], ...}}

    We validate before trusting it: the block must exist, every requested
    variable must be present, and all columns must be the same length.
    A silent mismatch here would misalign timestamps with values - the most
    dangerous bug in any time-series pipeline.
    """
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict):
        raise IngestError(f"{source} payload has no 'hourly' block")
    if "time" not in hourly:
        raise IngestError(f"{source} payload has no 'time' column")

    missing = [name for name in variables if name not in hourly]
    if missing:
        raise IngestError(f"{source} payload is missing variables: {', '.join(missing)}")

    lengths = {len(hourly["time"])} | {len(hourly[name]) for name in variables}
    if len(lengths) != 1:
        raise IngestError(f"{source} payload columns have different lengths: {sorted(lengths)}")
    if lengths == {0}:
        raise IngestError(f"{source} payload contains zero hourly rows")

    frame = pd.DataFrame({name: hourly[name] for name in variables})
    # The API returns naive strings like "2026-11-28T00:00". Because we request
    # timezone=UTC, utc=True attaches the UTC label without shifting the clock.
    frame.insert(0, "time", pd.to_datetime(hourly["time"], utc=True, errors="coerce"))

    bad_times = int(frame["time"].isna().sum())
    if bad_times:
        logger.warning("%s payload: dropping %d rows with unparseable timestamps", source, bad_times)
        frame = frame.dropna(subset=["time"])

    return frame.sort_values("time").reset_index(drop=True)


# --------------------------------------------------------------------------
# 3. Missing / invalid value handling
# --------------------------------------------------------------------------
def handle_missing_values(
    frame: pd.DataFrame,
    *,
    target: str = TARGET_COLUMN,
    max_gap: int = MAX_INTERPOLATED_GAP,
) -> tuple[pd.DataFrame, dict]:
    """Clean one city's frame and return it together with a repair report.

    Steps, in order (order matters):
      1. force numeric dtypes        - the API can send strings or nulls
      2. nullify impossible values   - negative PM2.5, AQI > 500, 9999 sentinels
      3. interpolate SHORT gaps only - at most ``max_gap`` hours, time-aware
      4. drop rows without the target- we cannot train on unknown PM2.5
      5. drop duplicate timestamps   - keeps the newest value per hour

    Nothing is invented silently: every action is counted in the report.
    """
    work = frame.copy()

    numeric_columns = [column for column in work.columns if column != "time"]
    for column in numeric_columns:
        work[column] = pd.to_numeric(work[column], errors="coerce")

    report: dict = {
        "rows_in": int(len(work)),
        "missing_before": {},
        "out_of_range": {},
        "imputed": {},
        "duplicates_removed": 0,
        "dropped_missing_target": 0,
        "rows_out": 0,
    }

    # --- step 2: physical validity ---------------------------------------
    for column, (low, high) in config.VALUE_RANGES.items():
        if column not in work.columns:
            continue
        invalid = work[column].notna() & ((work[column] < low) | (work[column] > high))
        count = int(invalid.sum())
        if count:
            work.loc[invalid, column] = float("nan")
            report["out_of_range"][column] = count

    for column in numeric_columns:
        report["missing_before"][column] = int(work[column].isna().sum())

    # --- step 3: short-gap interpolation ---------------------------------
    work = work.set_index("time")
    gap_before = work[numeric_columns].isna()
    work[numeric_columns] = work[numeric_columns].interpolate(
        method="time", limit=max_gap, limit_direction="both"
    )
    for column in numeric_columns:
        filled = int((gap_before[column] & work[column].notna()).sum())
        if filled:
            report["imputed"][column] = filled
    work = work.reset_index()

    # --- step 4 + 5: drop what we cannot use -----------------------------
    duplicates = int(work["time"].duplicated().sum())
    if duplicates:
        work = work.drop_duplicates(subset="time", keep="last")
        report["duplicates_removed"] = duplicates

    missing_target = int(work[target].isna().sum())
    if missing_target:
        work = work.dropna(subset=[target])
        report["dropped_missing_target"] = missing_target

    work = work.reset_index(drop=True)
    report["rows_out"] = int(len(work))
    return work, report


# --------------------------------------------------------------------------
# 4. Per-city and batch downloads
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# 3b. Observations only - never forecast hours
# --------------------------------------------------------------------------
def current_hour_utc(now: datetime | None = None) -> pd.Timestamp:
    """The newest timestamp that can still be an observation: this hour, on the hour.

    Open-Meteo answers with past hours *plus* forecast hours (that is how the
    same endpoint serves both products). A row stamped 20:00 is not a
    measurement at 15:00 - it is a prediction, and treating it as measured air
    quality would put tomorrow's guess on the dashboard, in the alert message
    and in the training target. So every row after this cutoff is dropped.
    """
    moment = pd.Timestamp(now or datetime.now(timezone.utc))
    if moment.tzinfo is None:
        moment = moment.tz_localize("UTC")
    return moment.tz_convert("UTC").floor("h")


def drop_future_rows(
    frame: pd.DataFrame,
    *,
    now: datetime | None = None,
    time_column: str = "time",
) -> tuple[pd.DataFrame, int]:
    """Remove forecast hours; keep everything at or before the current hour.

    Returns ``(observed_frame, number_of_rows_dropped)``. The count is reported
    rather than hidden, because "we silently threw away half the payload" is
    exactly the kind of thing that should show up in a log.
    """
    if frame.empty:
        return frame, 0
    if time_column not in frame.columns:
        raise IngestError(f"frame has no '{time_column}' column to filter on")

    cutoff = current_hour_utc(now)
    stamps = pd.to_datetime(frame[time_column], utc=True, errors="coerce")
    future = (stamps > cutoff) | stamps.isna()
    observed = frame.loc[~future].reset_index(drop=True)
    return observed, int(future.sum())


def fetch_city(
    city: str,
    *,
    session: requests.Session | None = None,
    sleep: Callable[[float], None] = time.sleep,
    past_days: int = config.PAST_DAYS,
    forecast_days: int = config.FORECAST_DAYS,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Download, merge and clean the data for one city.

    Two HTTP calls are made (air quality + weather) and merged on the hour.
    An inner join is deliberate: a row must have BOTH pollution and weather,
    otherwise the Phase 3 model would train on half-empty features.

    The result contains **observations only**: hours after ``now`` (default:
    the real clock) are forecast values and are dropped here, once, so no
    downstream phase can confuse a prediction with a measurement.
    """
    if city not in config.CITIES:
        raise IngestError(f"unknown city '{city}'; configured: {', '.join(config.CITIES)}")

    meta = config.CITIES[city]
    base_params = {
        "latitude": meta["lat"],
        "longitude": meta["lon"],
        "timezone": config.API_TIMEZONE,
        "past_days": past_days,
        "forecast_days": forecast_days,
    }

    http = session if session is not None else requests.Session()

    air_payload = fetch_json(
        config.AIR_QUALITY_URL,
        {**base_params, "hourly": ",".join(config.AIR_QUALITY_HOURLY)},
        session=http,
        sleep=sleep,
    )
    weather_payload = fetch_json(
        config.WEATHER_URL,
        {**base_params, "hourly": ",".join(config.WEATHER_HOURLY)},
        session=http,
        sleep=sleep,
    )

    air = parse_hourly(air_payload, config.AIR_QUALITY_HOURLY, source=f"{city} air quality")
    weather = parse_hourly(weather_payload, config.WEATHER_HOURLY, source=f"{city} weather")

    merged = air.merge(weather, on="time", how="inner")
    if merged.empty:
        raise IngestError(
            f"{city}: air-quality and weather hours do not overlap "
            f"({len(air)} vs {len(weather)} rows)"
        )

    clean, report = handle_missing_values(merged)
    if clean.empty:
        raise IngestError(f"{city}: every row was missing {TARGET_COLUMN} after cleaning")

    # Keep the current hour, drop everything after it (see current_hour_utc).
    clean, dropped_future = drop_future_rows(clean, now=now)
    report["dropped_future_hours"] = dropped_future
    report["cutoff"] = current_hour_utc(now).strftime("%Y-%m-%dT%H:%M:%SZ")
    if dropped_future:
        logger.info(
            "%s: dropped %d forecast hours after %s",
            city, dropped_future, report["cutoff"],
        )
    if clean.empty:
        raise IngestError(
            f"{city}: the API returned forecasts only, nothing at or before {report['cutoff']}"
        )

    clean.insert(0, "city", city)
    clean.insert(1, "latitude", meta["lat"])
    clean.insert(2, "longitude", meta["lon"])
    clean.attrs["missing_report"] = report
    logger.info("%s: %d clean hourly rows (%d repaired)", city, len(clean), sum(report["imputed"].values()))
    return clean


@dataclass
class CityResult:
    """Outcome of one city inside a batch run - success or failure."""

    city: str
    rows: int = 0
    frame: pd.DataFrame | None = None
    error: str | None = None
    report: dict = field(default_factory=dict)


def ingest_all(
    cities: Sequence[str] | None = None,
    *,
    session: requests.Session | None = None,
    sleep: Callable[[float], None] = time.sleep,
    past_days: int = config.PAST_DAYS,
    forecast_days: int = config.FORECAST_DAYS,
    now: datetime | None = None,
) -> tuple[pd.DataFrame, list[CityResult]]:
    """Download every city, isolating failures.

    Returns ``(combined_dataframe, results)``. If Delhi fails but Mumbai works,
    you still get Mumbai's data plus a clear error entry for Delhi - which is
    exactly how a production cron job should behave at 3 AM.
    """
    names = list(cities) if cities is not None else list(config.CITIES)
    results: list[CityResult] = []
    frames: list[pd.DataFrame] = []

    for name in names:
        try:
            frame = fetch_city(
                name,
                session=session,
                sleep=sleep,
                past_days=past_days,
                forecast_days=forecast_days,
                now=now,
            )
        except IngestError as exc:
            logger.error("%s: ingestion failed - %s", name, exc)
            results.append(CityResult(city=name, error=str(exc)))
            continue

        frames.append(frame)
        results.append(
            CityResult(
                city=name,
                rows=len(frame),
                frame=frame,
                report=frame.attrs.get("missing_report", {}),
            )
        )

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return combined, results


# --------------------------------------------------------------------------
# 5. Saving + command line entry point
# --------------------------------------------------------------------------
def save_frame(frame: pd.DataFrame, path) -> str:
    """Write the combined frame to CSV (Phase 2 loads this into SQLite)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # keep the timestamps unambiguous in the file itself
    to_write = frame.copy()
    to_write["time"] = pd.to_datetime(to_write["time"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    to_write.to_csv(path, index=False, encoding="utf-8")
    return str(path)


def _print_summary(results: Sequence[CityResult]) -> None:
    """ASCII-only table (Windows consoles are cp1252 and crash on 'micro')."""
    header = f"{'city':<12}{'rows':>6}{'imputed':>9}{'out_of_rng':>12}{'dropped':>9}  status"
    print(header)
    print("-" * len(header))
    for result in results:
        if result.error:
            print(f"{result.city:<12}{'-':>6}{'-':>9}{'-':>12}{'-':>9}  FAILED: {result.error}")
            continue
        report = result.report or {}
        imputed = sum(report.get("imputed", {}).values())
        out_of_range = sum(report.get("out_of_range", {}).values())
        dropped = report.get("dropped_missing_target", 0)
        print(f"{result.city:<12}{result.rows:>6}{imputed:>9}{out_of_range:>12}{dropped:>9}  ok")


def main(argv: Sequence[str] | None = None) -> int:
    """Download live data and write data/raw_air_quality.csv.

    Exit code 0 = every city succeeded, 1 = at least one city failed
    (GitHub Actions uses this to turn the job red in Phase 4).
    """
    parser = argparse.ArgumentParser(description="Download live Open-Meteo air quality + weather.")
    parser.add_argument("--cities", nargs="*", default=None, help="city names (default: all six)")
    parser.add_argument("--past-days", type=int, default=config.PAST_DAYS)
    parser.add_argument("--forecast-days", type=int, default=config.FORECAST_DAYS)
    parser.add_argument(
        "--out",
        default=str(config.DATA_DIR / "raw_air_quality.csv"),
        help="CSV output path",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    frame, results = ingest_all(
        args.cities, past_days=args.past_days, forecast_days=args.forecast_days
    )

    _print_summary(results)
    failures = [result for result in results if result.error]

    if frame.empty:
        print("\nNo data downloaded - nothing written.")
        return 1

    written = save_frame(frame, Path(args.out))

    print(f"\n{len(frame)} rows x {len(frame.columns)} columns -> {written}")
    print(f"cities ok: {len(results) - len(failures)}/{len(results)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

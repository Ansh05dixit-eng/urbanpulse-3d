"""Phase 6 - cold-start bootstrap for the hosted dashboard.

THE PROBLEM THIS SOLVES
-----------------------
`data/urbanpulse.db` and `models/*.joblib` are git-ignored on purpose: binaries
in Git bloat every clone and go stale the moment the cron writes new rows. That
is correct for the pipeline, but Streamlit Community Cloud clones the repo and
gets *nothing* to draw - which is why a freshly deployed dashboard would show
"no readings yet" forever.

THE SOLUTION
------------
Ship one small, text-only snapshot of real data (`data/seed_readings.csv`,
~250 KB, diff-friendly, committed) and rebuild the rest on first load:

    empty container
        -> data/urbanpulse.db      does it hold readings?   no  -> load the seed CSV
        -> models/pm25_*.joblib    do all six exist?        no  -> retrain from SQLite
        -> dashboard renders

That is called **cold-start provisioning**, and it is the same pattern used for
demo environments and preview deployments: keep the source of truth small and
reproducible, derive the heavy artifacts.

WHY NOT JUST COMMIT THE DATABASE AND THE MODELS?
------------------------------------------------
* A Random Forest with 300 trees is a multi-megabyte pickle; six of them turn
  every `git clone` into a slow download and every diff into noise.
* Committed binaries rot: the moment the GitHub Action ingests new data, the
  committed copies are wrong and nobody notices.
* The seed CSV is reviewable in a pull request, and it is the one artefact that
  could not be regenerated without network access.

Streamlit Community Cloud containers are ephemeral, so this runs again after a
reboot - it takes a few seconds because the seed is local and training uses a
week of data. Nothing here needs an API key or a paid service.

Run it:
    python -m src.bootstrap                 # make sure the app has data + models
    python -m src.bootstrap --export-seed   # rewrite data/seed_readings.csv from SQLite
    python -m src.bootstrap --refresh       # pull live Open-Meteo data, then retrain
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

from src import config, db, ingest, train

logger = logging.getLogger(__name__)

# The committed snapshot the hosted app boots from.
SEED_FILENAME = "seed_readings.csv"

# Exactly the columns Phase 2's loader requires - nothing more, so the file
# stays small and its header doubles as documentation.
SEED_COLUMNS = ["city", "time", *db.READING_COLUMNS]


class BootstrapError(RuntimeError):
    """Raised when the app cannot be given a usable database or models."""


# --------------------------------------------------------------------------
# 1. Export: committed snapshot <- existing SQLite
# --------------------------------------------------------------------------
def export_seed(
    *,
    db_path: Path | str | None = None,
    out_path: Path | str | None = None,
) -> dict:
    """Write the current database to a portable CSV snapshot.

    Run this once after a good live ingestion and commit the result. It is the
    only step that needs a populated local database, which is why the file is
    regenerated rarely rather than by the cron job.
    """
    source = Path(db_path or config.DB_PATH)
    if not source.is_file():
        raise BootstrapError(f"no database at {source} - run `python -m src.db` first")

    destination = Path(out_path or (config.DATA_DIR / SEED_FILENAME))
    connection = db.connect(source)
    try:
        db.init_db(connection)
        frame = pd.read_sql_query(
            f"""
            SELECT c.name AS city, r.observed_at AS time,
                   {', '.join('r.' + column for column in db.READING_COLUMNS)}
            FROM readings r
            JOIN cities c ON c.city_id = r.city_id
            ORDER BY c.name, r.observed_at
            """,
            connection,
        )
    finally:
        connection.close()

    if frame.empty:
        raise BootstrapError(
            f"{source} has no readings - ingest data before exporting a seed snapshot"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    frame[SEED_COLUMNS].to_csv(destination, index=False, encoding="utf-8")

    return {
        "path": str(destination),
        "rows": int(len(frame)),
        "cities": int(frame["city"].nunique()),
        "from": str(frame["time"].min()),
        "to": str(frame["time"].max()),
    }


# --------------------------------------------------------------------------
# 2. Database
# --------------------------------------------------------------------------
def ensure_database(
    *,
    db_path: Path | str | None = None,
    seed_csv: Path | str | None = None,
    force: bool = False,
) -> dict:
    """Make sure SQLite holds rows, loading the committed seed if it is empty.

    Idempotent in both directions: an already-populated database is left alone
    (``status: existing``), and loading the seed twice inserts nothing new
    because Phase 2's loader uses ``INSERT OR IGNORE``.
    """
    target = Path(db_path or config.DB_PATH)
    seed = Path(seed_csv or (target.parent / SEED_FILENAME))

    connection = db.connect(target)
    try:
        db.init_db(connection)
        existing = int(db.count_rows(connection)["readings"])
        if existing and not force:
            # A persisted container (or an old local file) may still carry rows
            # from before ingestion dropped forecast hours. Heal it here too,
            # not just in the loader, because this path never loads a CSV.
            pruned = db.prune_future_readings(connection)
            return {
                "status": "existing",
                "db_path": str(target),
                "readings": int(db.count_rows(connection)["readings"]),
                "pruned": pruned,
            }

        if not seed.is_file():
            raise BootstrapError(
                f"database {target} is empty and there is no seed file at {seed}.\n"
                "Locally run `python -m src.ingest` then `python -m src.db`; "
                "for deployment commit the seed CSV."
            )

        stats = db.load_csv(connection, seed, source_label=seed.name)
        pruned = int(stats.get("rows_pruned", 0))
        total = int(db.count_rows(connection)["readings"])
    finally:
        connection.close()

    logger.info("seeded %s from %s (%d rows)", target, seed.name, total)
    return {
        "status": "seeded",
        "db_path": str(target),
        "readings": total,
        "inserted": int(stats["rows_inserted"]),
        "seed_rows": int(stats["rows_read"]),
        "pruned": pruned,
        "seed_path": str(seed),
    }


# --------------------------------------------------------------------------
# 3. Models
# --------------------------------------------------------------------------
def ensure_models(
    *,
    connection: sqlite3.Connection | None = None,
    models_dir: Path | str | None = None,
    cities: Sequence[str] | None = None,
    force: bool = False,
    rf_params: Mapping | None = None,
) -> dict:
    """Train any city whose ``.joblib`` artifact is missing.

    Checking the files (instead of always retraining) keeps a warm container
    fast: the second page load finds six artifacts and returns immediately.
    """
    directory = Path(models_dir or config.MODELS_DIR)
    chosen = list(cities) if cities else list(config.CITIES)

    missing = [
        city
        for city in chosen
        if not (directory / train.MODEL_FILENAME.format(city=city.replace(" ", "_"))).is_file()
    ]
    metrics_missing = not (directory / train.METRICS_FILENAME).is_file()

    if not missing and not metrics_missing and not force:
        return {"status": "existing", "models_dir": str(directory), "cities": chosen}

    own_connection = connection is None
    conn = connection or db.connect()
    try:
        payload = train.train_all(
            conn, cities=chosen, output_dir=directory, rf_params=rf_params
        )
    finally:
        if own_connection:
            conn.close()

    logger.info("trained %d cities into %s", len(payload["cities"]), directory)
    return {
        "status": "trained",
        "models_dir": str(directory),
        "cities": sorted(payload["cities"]),
        "failures": payload.get("failures", {}),
        "generated_at": payload.get("generated_at"),
        "reason": f"missing artifacts for: {', '.join(missing)}" if missing else "metrics.json missing",
    }


# --------------------------------------------------------------------------
# 4. Everything the dashboard needs
# --------------------------------------------------------------------------
def ensure_ready(
    *,
    db_path: Path | str | None = None,
    models_dir: Path | str | None = None,
    seed_csv: Path | str | None = None,
    cities: Sequence[str] | None = None,
    force: bool = False,
    rf_params: Mapping | None = None,
) -> dict:
    """Seed the database, then guarantee every model exists. Safe to call twice.

    When the database was just seeded, the models are retrained even if files
    happen to exist: the artifacts and the rows must describe the same week,
    otherwise ``metrics.json`` would quote accuracy measured on other data.
    """
    database = ensure_database(db_path=db_path, seed_csv=seed_csv, force=force)

    connection = db.connect(db_path or config.DB_PATH)
    try:
        models = ensure_models(
            connection=connection,
            models_dir=models_dir,
            cities=cities,
            force=force or database["status"] == "seeded",
            rf_params=rf_params,
        )
    finally:
        connection.close()

    return {"database": database, "models": models}


# --------------------------------------------------------------------------
# 5. Live refresh (the dashboard button, and `--refresh`)
# --------------------------------------------------------------------------
def refresh_from_api(
    cities: Sequence[str] | None = None,
    *,
    past_days: int = config.PAST_DAYS,
    db_path: Path | str | None = None,
    models_dir: Path | str | None = None,
    raw_csv: Path | str | None = None,
    rf_params: Mapping | None = None,
) -> dict:
    """Download fresh Open-Meteo data, load it, and retrain.

    This is what makes a hosted demo stay honest: instead of pretending a
    frozen CSV is live, the page offers an explicit refresh that calls the same
    ingestion code the cron job uses. The container keeps the rows until it is
    recycled; the GitHub Action remains the durable store.
    """
    frame, results = ingest.ingest_all(cities, past_days=past_days)
    failures = {result.city: result.error for result in results if result.error}

    if frame.empty:
        detail = "; ".join(f"{city}: {error}" for city, error in failures.items())
        raise BootstrapError(f"Open-Meteo returned no usable rows. {detail}".strip())

    csv_path = Path(raw_csv or (config.DATA_DIR / "raw_air_quality.csv"))
    ingest.save_frame(frame, csv_path)

    target = Path(db_path or config.DB_PATH)
    connection = db.connect(target)
    try:
        db.init_db(connection)
        stats = db.load_csv(connection, csv_path)
        trained = train.train_all(
            connection,
            cities=sorted(frame["city"].unique()),
            output_dir=models_dir or config.MODELS_DIR,
            rf_params=rf_params,
        )
        total = int(db.count_rows(connection)["readings"])
    finally:
        connection.close()

    return {
        "rows_downloaded": int(len(frame)),
        "rows_inserted": int(stats["rows_inserted"]),
        "rows_ignored": int(stats["rows_ignored"]),
        "readings": total,
        "cities": sorted(trained["cities"]),
        "failures": failures,
        "csv": str(csv_path),
    }


# --------------------------------------------------------------------------
# 6. CLI
# --------------------------------------------------------------------------
def _print_report(report: Mapping) -> None:
    database = report["database"]
    models = report["models"]

    print("\n=== DATABASE ===")
    print(f"status           : {database['status']}")
    print(f"file             : {database['db_path']}")
    print(f"readings in db   : {database['readings']}")
    if database.get("pruned"):
        print(f"forecast rows pruned: {database['pruned']}")
    if database["status"] == "seeded":
        print(f"seed rows read   : {database['seed_rows']}")
        print(f"rows inserted    : {database['inserted']}")

    print("\n=== MODELS ===")
    print(f"status           : {models['status']}")
    print(f"directory        : {models['models_dir']}")
    print(f"cities           : {', '.join(models['cities'])}")
    if models["status"] == "trained":
        print(f"reason           : {models.get('reason')}")
        if models.get("failures"):
            print(f"failures         : {models['failures']}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Give the dashboard a populated SQLite database and trained models."
    )
    parser.add_argument("--db", default=str(config.DB_PATH))
    parser.add_argument("--models-dir", default=str(config.MODELS_DIR))
    parser.add_argument("--seed", default=None, help="seed CSV (default: next to the database)")
    parser.add_argument("--export-seed", action="store_true",
                        help="write the committed seed CSV from the current database, then exit")
    parser.add_argument("--refresh", action="store_true",
                        help="download live Open-Meteo data, load it and retrain")
    parser.add_argument("--cities", nargs="*", default=None)
    parser.add_argument("--force", action="store_true", help="reload the seed and retrain anyway")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    if args.export_seed:
        summary = export_seed(db_path=args.db, out_path=args.seed)
        print("\n=== SEED EXPORTED ===")
        print(f"file   : {summary['path']}")
        print(f"rows   : {summary['rows']}  ({summary['cities']} cities)")
        print(f"window : {summary['from']} -> {summary['to']}")
        print("\nCommit this file: it is what the hosted app boots from.")
        return 0

    if args.refresh:
        report = refresh_from_api(
            args.cities,
            db_path=args.db,
            models_dir=args.models_dir,
        )
        print("\n=== LIVE REFRESH ===")
        print(f"rows downloaded : {report['rows_downloaded']}")
        print(f"rows inserted   : {report['rows_inserted']}")
        print(f"rows ignored    : {report['rows_ignored']}  (already stored)")
        print(f"readings in db  : {report['readings']}")
        print(f"models retrained: {', '.join(report['cities'])}")
        if report["failures"]:
            print(f"city failures   : {report['failures']}")
        return 0

    report = ensure_ready(
        db_path=args.db,
        models_dir=args.models_dir,
        seed_csv=args.seed,
        cities=args.cities,
        force=args.force,
    )
    _print_report(report)
    print("\nThe dashboard can start: `streamlit run app.py`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Phase 8 - deployment acceptance tests: "can a stranger open it?".

WHY THIS FILE EXISTS
--------------------
The other 190-odd tests prove each module in isolation. None of them answers the
question that decides whether the portfolio link actually works: *on a machine
that has none of my local files, does this page boot and draw?*

Streamlit Community Cloud starts every app from an empty container. Git
deliberately ignores ``data/urbanpulse.db`` and ``models/*.joblib``, so the
first request must seed SQLite from the committed CSV and train six models
before one chart is drawn. This suite reproduces that container in a temporary
folder and drives the real ``app.py`` with Streamlit's own headless test runner
(``streamlit.testing.v1.AppTest``), then audits the deployment contract:
exactly pinned versions, a committed dark theme, and no secret or generated
file in Git.

WHAT IT CHECKS, IN ORDER
------------------------
1. The committed seed CSV can rebuild the database (shape, uniqueness, no
   future rows, small enough to commit).
2. ``requirements.txt`` is exactly pinned, so the cloud builds what was tested.
3. ``.streamlit/config.toml`` is committed, dark and secret-free.
4. Git tracks the five files a deployment needs and tracks no secrets,
   databases or model binaries.
5. An empty container seeds and trains all six cities, then is idempotent.
6. The real app renders every panel from that empty container, cold.
7. Every sidebar/forecast/simulator control can be moved without an exception.
8. The alert simulator produces a complete email (this caught a real bug:
   the PM2.5 column used to say "n/a" forever).
9. A missing seed shows a fix, not a raw traceback.

Run only this file:

    python -m pytest tests/test_acceptance.py -v

It takes about 20-30 seconds because it really trains six models twice - that
is the point. The rest of the suite is fast.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pandas as pd
import pytest

from src import bootstrap, config

REPO = Path(__file__).resolve().parent.parent
APP_FILE = REPO / "app.py"
SEED_FILE = REPO / "data" / bootstrap.SEED_FILENAME

# Files a deployment cannot work without (Streamlit Cloud reads exactly these).
REQUIRED_TRACKED = (
    "app.py",
    "requirements.txt",
    "data/seed_readings.csv",
    "models/metrics.json",
    ".streamlit/config.toml",
)

# Package names that must be present: the dashboard imports all of them.
CORE_PACKAGES = {"streamlit", "pydeck", "plotly", "pandas", "numpy", "scikit-learn"}

# A requirements line like "streamlit==1.67.0" or "pkg[extra]==1.2.3".
PINNED_LINE = re.compile(r"^[A-Za-z0-9_.\-]+(\[[A-Za-z0-9_,\-]+\])?==[^\s#]+$")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def copy_deployable_payload(root: Path, *, with_seed: bool = True) -> Path:
    """Copy only the files Git tracks into ``root`` - i.e. a fresh container.

    Nothing generated is copied: no ``.db``, no ``.joblib``, no ``__pycache__``.
    That is exactly the state Streamlit Community Cloud unpacks on first boot.
    """
    shutil.copytree(
        REPO / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__")
    )
    for name in ("app.py", "requirements.txt"):
        shutil.copy2(REPO / name, root / name)

    (root / "data").mkdir()
    if with_seed:
        shutil.copy2(SEED_FILE, root / "data" / bootstrap.SEED_FILENAME)

    (root / ".streamlit").mkdir()
    shutil.copy2(REPO / ".streamlit" / "config.toml", root / ".streamlit" / "config.toml")
    return root


def run_probe(code: str, cwd: Path, timeout: int = 900) -> dict:
    """Run a small Python program in ``cwd`` and return the JSON it printed.

    A subprocess (not an in-process import) is deliberate: it guarantees the
    app imports ``src`` from the fresh folder, so every path in ``config.py``
    points inside that folder. That is what a cloud container looks like.
    """
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    marker = "PROBE"
    payload = next(
        (line[len(marker):] for line in result.stdout.splitlines() if line.startswith(marker)),
        None,
    )
    assert result.returncode == 0, (
        f"probe exited {result.returncode}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    assert payload is not None, (
        f"probe printed no result\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    return json.loads(payload)


def slider(app, prefix: str):
    """Find a slider by the start of its label (index order is not a contract)."""
    return next(item for item in app.slider if item.label.startswith(prefix))


def load_app():
    """Boot the real dashboard headlessly, the way a browser's first visit does."""
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(APP_FILE), default_timeout=900)
    app.run()
    return app


BOOTSTRAP_PROBE = """
import json
from src import bootstrap, config, db

first = bootstrap.ensure_ready()
second = bootstrap.ensure_ready()

connection = db.connect()
counts = db.count_rows(connection)
future = connection.execute(
    "SELECT COUNT(*) FROM readings WHERE observed_at > ?", (db.utc_now_iso(),)
).fetchone()[0]
connection.close()

print("PROBE" + json.dumps({
    "first": first,
    "second": second,
    "counts": counts,
    "future": int(future),
    "joblibs": sorted(path.name for path in config.MODELS_DIR.glob("*.joblib")),
    "metrics": (config.MODELS_DIR / "metrics.json").is_file(),
}))
"""

APP_PROBE = """
import json
from streamlit.testing.v1 import AppTest

app = AppTest.from_file("app.py", default_timeout=900)
app.run()

# When cold start fails, the app stops before the forecast picker exists, so
# this lookup must tolerate a missing widget instead of raising KeyError.
try:
    cities = list(app.selectbox(key="forecast_city").options)
except KeyError:
    cities = []

print("PROBE" + json.dumps({
    "exceptions": [element.message for element in app.exception],
    "errors": [element.value for element in app.error],
    "decks": len(app.get("deck_gl_json_chart")),
    "plotly": len(app.get("plotly_chart")),
    "tables": [list(frame.value.shape) for frame in app.dataframe],
    "cities": cities,
    "captions": [element.value for element in app.caption],
}))
"""


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def empty_container(tmp_path_factory) -> Path:
    """A booted-from-nothing container shared by the bootstrap test."""
    return copy_deployable_payload(tmp_path_factory.mktemp("cloud_container"))


@pytest.fixture
def fresh_container(tmp_path) -> Path:
    """A brand-new container for one test: no database, no models, no cache."""
    return copy_deployable_payload(tmp_path / "container")


# --------------------------------------------------------------------------
# 1. The committed seed is deployable
# --------------------------------------------------------------------------
def test_committed_seed_can_rebuild_the_database():
    seed = pd.read_csv(SEED_FILE)

    assert list(seed.columns) == bootstrap.SEED_COLUMNS
    assert len(seed) > 500, "the seed must carry enough history for 24-hour lags"
    assert set(seed["city"]) == set(config.CITIES)
    assert not seed.duplicated(subset=["city", "time"]).any()

    observed = pd.to_datetime(seed["time"], utc=True)
    now = pd.Timestamp.now(tz="UTC")
    assert (observed <= now).all(), "a future row would be pruned on load - fix the export"

    for column in ("pm2_5", "us_aqi", "wind_speed_10m", "relative_humidity_2m"):
        assert seed[column].notna().all(), f"{column} must never be missing in the seed"

    # A stale snapshot is not a crash, but it silently turns the demo into an
    # archive. A year is deliberately generous: CI should not fail just because
    # nobody refreshed the data for a semester.
    assert (now - observed.max()) < pd.Timedelta(days=365)

    # Git stores this file forever; keep it small enough to stay a snapshot.
    assert SEED_FILE.stat().st_size < 1_000_000


# --------------------------------------------------------------------------
# 2. Pinned dependencies (the cloud installs what was tested)
# --------------------------------------------------------------------------
def test_requirements_are_pinned_exactly():
    lines = [
        line.split("#", 1)[0].strip()   # drop trailing comments like "pkg==1.0  # why"
        for line in (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines()
    ]
    lines = [line for line in lines if line]

    offenders = [line for line in lines if not PINNED_LINE.match(line)]
    assert not offenders, f"unpinned requirement(s): {offenders}"

    names = [re.split(r"[=\[]", line, maxsplit=1)[0].lower() for line in lines]
    assert len(names) == len(set(names)), "a package is listed twice"
    assert CORE_PACKAGES.issubset(set(names))


# --------------------------------------------------------------------------
# 3. The committed Streamlit theme
# --------------------------------------------------------------------------
def test_streamlit_theme_is_committed_dark_and_secret_free():
    text = (REPO / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    settings = tomllib.loads(text)

    assert settings["theme"]["base"] == "dark"
    assert settings["theme"]["backgroundColor"].startswith("#")
    assert settings["theme"]["textColor"].startswith("#")
    assert settings["browser"]["gatherUsageStats"] is False
    # Secrets belong in the cloud dashboard, never in a committed file.
    assert "password" not in text.lower()
    assert "api_key" not in text.lower()


# --------------------------------------------------------------------------
# 4. Git tracks what deployment needs, and nothing it must not
# --------------------------------------------------------------------------
def test_git_tracks_the_deployable_payload_and_no_secrets():
    git = shutil.which("git")
    if git is None:  # pragma: no cover - only on machines without Git
        pytest.skip("git is not installed")

    result = subprocess.run(
        [git, "ls-files"], cwd=str(REPO), capture_output=True, text=True, timeout=60
    )
    tracked = [line.strip() for line in result.stdout.splitlines() if line.strip()]

    for required in REQUIRED_TRACKED:
        assert required in tracked, f"{required} is not committed, so the app cannot boot"

    for path in tracked:
        assert path != ".env", ".env contains secrets and must never be committed"
        assert not path.endswith(".db"), f"generated database tracked: {path}"
        assert not path.endswith(".joblib"), f"model binary tracked: {path}"
        assert "secrets.toml" not in path, f"secret file tracked: {path}"
        assert not path.startswith(".logs/"), f"log file tracked: {path}"
        assert "__pycache__" not in path and ".pytest_cache" not in path


# --------------------------------------------------------------------------
# 5. An empty container provisions itself, then does nothing twice
# --------------------------------------------------------------------------
def test_empty_container_seeds_and_trains_every_city(empty_container):
    report = run_probe(BOOTSTRAP_PROBE, empty_container)

    assert report["first"]["database"]["status"] == "seeded"
    assert report["first"]["models"]["status"] == "trained"
    assert report["first"]["models"]["failures"] == {}

    seed = pd.read_csv(SEED_FILE)
    now = pd.Timestamp.now(tz="UTC")
    expected_rows = int((pd.to_datetime(seed["time"], utc=True) <= now).sum())

    assert report["counts"]["readings"] == expected_rows
    assert report["counts"]["cities"] == len(config.CITIES)
    assert report["future"] == 0, "the dashboard must never show an unmeasured future hour"

    assert len(report["joblibs"]) == len(config.CITIES)
    assert report["metrics"] is True, "metrics.json drives every accuracy caption"

    # Second boot in the same container: warm, cheap, and it changes nothing.
    assert report["second"]["database"]["status"] == "existing"
    assert report["second"]["models"]["status"] == "existing"
    assert report["second"]["database"]["readings"] == expected_rows


# --------------------------------------------------------------------------
# 6. The real app renders from an empty container (the deployment scenario)
# --------------------------------------------------------------------------
def test_empty_container_renders_the_whole_dashboard(fresh_container):
    assert not (fresh_container / "data" / "urbanpulse.db").exists()
    assert not (fresh_container / "models").exists()

    report = run_probe(APP_PROBE, fresh_container)

    assert report["exceptions"] == [], "the first page load must not raise"
    assert report["errors"] == []

    assert report["decks"] == 1, "the 3D map is missing"
    assert report["plotly"] == 2, "the 3D cloud and the forecast chart must both draw"
    assert [len(config.CITIES), 6] in report["tables"], "city ranking must list six cities"
    assert sorted(report["cities"]) == sorted(config.CITIES)

    # The accuracy caption only appears when the freshly trained metrics.json
    # was written AND read back - proof the cold-start artifacts are wired up.
    assert any("MAE" in caption for caption in report["captions"])

    # The first request created everything it needed.
    assert (fresh_container / "data" / "urbanpulse.db").is_file()
    assert len(list((fresh_container / "models").glob("*.joblib"))) == len(config.CITIES)


# --------------------------------------------------------------------------
# 7. Every control can be moved without breaking the page
# --------------------------------------------------------------------------
def test_dashboard_survives_every_control_state():
    app = load_app()
    assert not list(app.exception)
    assert len(app.get("deck_gl_json_chart")) == 1

    for city in config.CITIES:
        app.selectbox(key="forecast_city").set_value(city).run()
        assert not list(app.exception), f"forecasting {city} raised"
        assert any("MAE" in caption.value for caption in app.caption), (
            f"{city} lost its measured-accuracy caption"
        )

    for horizon in (6, 48):
        slider(app, "Forecast horizon").set_value(horizon).run()
        assert not list(app.exception)
        assert any(f"next {horizon} hours" in block.value for block in app.markdown), (
            "the forecast panel title did not follow the slider"
        )

    for window in (24, 168):
        slider(app, "History window").set_value(window).run()
        assert not list(app.exception)


# --------------------------------------------------------------------------
# 8. The alert simulator rehearses a complete email
# --------------------------------------------------------------------------
def test_alert_simulator_rehearses_a_complete_email():
    app = load_app()

    # Dry run against the real database: either an alert body or a clear
    # "nothing above this threshold" note - never silence.
    next(button for button in app.button if button.label == "Check the live database").click().run()
    assert not list(app.exception)
    assert app.code or app.info

    # Simulated value: the emailed body must be complete. This used to print
    # "PM2.5 n/a" on every rehearsal because the app passed None.
    next(radio for radio in app.radio if radio.label == "Mode").set_value(
        "Simulate a value"
    ).run()
    app.selectbox(key="sim_city").set_value("Chennai").run()
    next(
        field for field in app.number_input if field.label.startswith("Simulated AQI")
    ).set_value(340).run()
    next(
        field for field in app.number_input if field.label.startswith("Simulated PM2.5")
    ).set_value(250.0).run()
    next(button for button in app.button if button.label == "Build the simulated alert").click().run()

    assert not list(app.exception)
    body = "\n".join(block.value for block in app.code)
    assert "URBANPULSE AIR QUALITY ALERT" in body
    assert "Chennai" in body
    assert "AQI 340" in body
    assert "Very Poor" in body, "the CPCB band must be spelled out"
    assert "250.0" in body, "the simulated PM2.5 must reach the email"
    assert "n/a" not in body
    assert "Source: Open-Meteo (free) | urbanpulse-3d" in body


# --------------------------------------------------------------------------
# 9. A broken deployment explains itself
# --------------------------------------------------------------------------
def test_missing_seed_shows_the_fix_instead_of_a_traceback(tmp_path):
    broken = copy_deployable_payload(tmp_path / "no_seed", with_seed=False)

    report = run_probe(APP_PROBE, broken)

    assert report["exceptions"] == [], "a missing seed must not produce a raw traceback"
    assert any("seed_readings.csv" in message for message in report["errors"]), (
        "the error must name the file the user has to commit"
    )

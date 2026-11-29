# UrbanPulse 2.0 (3D)

Live Indian city air-quality (AQI) forecaster, health-alert bot and interactive
3D WebGL dashboard. 100% Python, 100% free stack.

> **Status: Phase 2 complete — environment, live ingestion and SQLite.**
> Later phases add the ML forecaster, Telegram alerts, the 3D dashboard and
> deployment. This README becomes the recruiter-ready version in Phase 7
> (architecture diagram, measured metrics, 3D screenshots).

## Planned stack (all free / open-source)

| Layer | Tool |
|---|---|
| Live data | Open-Meteo Air Quality + Weather API (no API key) |
| Storage | SQLite (`data/urbanpulse.db`) |
| ML | scikit-learn — Linear Regression vs Random Forest |
| 3D dashboard | Streamlit + PyDeck (WebGL) + Plotly 3D |
| Automation | GitHub Actions (cron) + Telegram Bot API |
| Hosting | Streamlit Community Cloud |

## Project layout

```
urbanpulse-3d/
├── .github/workflows/   # scheduled automation        (Phase 4)
├── data/                # SQLite database + CSV reports (git-ignored)
├── models/              # trained model artifacts      (git-ignored)
├── scripts/             # setup + one-off run helpers
├── src/
│   ├── config.py        # paths, 6 cities, AQI bands    [done]
│   ├── ingest.py        # Open-Meteo downloader         [done]
│   ├── db.py            # SQLite schema + queries       [done]
│   ├── features.py      # lag + weather features        (Phase 3)
│   ├── model.py         # train / evaluate / save       (Phase 3)
│   └── alerts.py        # Telegram alerts               (Phase 4)
├── tests/
│   ├── conftest.py      # puts the project root on sys.path
│   ├── test_ingest.py   # 27 offline tests + 1 opt-in live test
│   └── test_db.py       # 33 tests: schema, dedupe, analytics
├── app.py               # Streamlit 3D dashboard       (Phase 5)
└── requirements.txt
```

## Local setup (Windows, Git Bash)

```bash
# 1. create the isolated Python 3.11 environment
"C:/Users/Amita/anaconda3/python.exe" -m venv .venv

# 2. activate it
source .venv/Scripts/activate

# 3. install dependencies
python -m pip install -r requirements.txt

# 4. verify everything
python scripts/verify_setup.py
```

## Phase 1 — live ingestion (done)

```bash
source .venv/Scripts/activate
python -m src.ingest                        # all six cities
python -m src.ingest --cities Delhi Pune    # a subset
python -m pytest                            # 27 offline tests (~2s)
URBANPULSE_LIVE=1 python -m pytest -m live  # 1 test against the real API
```

Each run writes `data/raw_air_quality.csv` (git-ignored): one row per
city-hour with 12 measurements (7 pollutants/AQI + 5 weather variables).

The last real run produced **1,296 rows, 6/6 cities, 0 missing values**,
covering 2026-11-22 → 2026-11-30 (UTC):

| city | mean PM2.5 (ug/m3) | mean US AQI | mean humidity (%) | mean wind (km/h) |
|---|---|---|---|---|
| Delhi | 130.2 | 208.7 | 66.8 | 3.9 |
| Mumbai | 65.2 | 171.2 | 53.0 | 6.9 |
| Pune | 44.3 | 123.2 | 49.6 | 4.8 |
| Hyderabad | 30.4 | 92.6 | 63.5 | 6.6 |
| Bengaluru | 20.3 | 74.0 | 71.4 | 9.9 |
| Chennai | 19.0 | 70.5 | 79.1 | 9.8 |

### Reliability built into the ingestion layer

- **Retries with exponential backoff** — 2s, 4s, then 8s; 4xx fails fast
  because a malformed request will never become valid by asking again.
- **Payload validation** — a missing variable or misaligned column lengths
  raises a clear error instead of silently shifting timestamps by one hour.
- **Physical validity guards** — negative PM2.5, AQI > 500 or 9999-style
  sentinels become *missing*, never training data.
- **Gap policy** — at most 3 consecutive missing hours are interpolated;
  longer holes stay missing and rows without PM2.5 are dropped.
- **Failure isolation** — if one city's API call dies, the other five still
  return data and the CLI exits non-zero so CI turns red.

## Phase 2 — SQLite storage (done)

```bash
python -m src.db                                  # create schema + load CSV + report
python -m pytest tests/test_db.py -v               # 33 database tests
```

### Schema (normalised)

```
cities(city_id PK, name UNIQUE, state, latitude, longitude)
readings(reading_id PK, city_id FK -> cities, observed_at, pm2_5, pm10,
         carbon_monoxide, nitrogen_dioxide, sulphur_dioxide, ozone, us_aqi,
         temperature_2m, relative_humidity_2m, wind_speed_10m,
         precipitation, surface_pressure, ingested_at,
         UNIQUE (city_id, observed_at))      <- the deduplication rule
ingest_runs(run_id, started_at, finished_at, rows_read, rows_inserted,
            rows_ignored, rows_rejected, status, note)
```

`UNIQUE (city_id, observed_at)` + `INSERT OR IGNORE` makes the pipeline
idempotent: running it every 6 hours over a 7-day overlap window never
inflates the table. Measured on the real data:

| Run | rows read | inserted | ignored | readings in DB |
|---|---|---|---|---|
| 1 (empty DB) | 1,296 | 1,296 | 0 | 1,296 |
| 2 (same CSV) | 1,296 | **0** | 1,296 | 1,296 |

### Analytical queries (dashboard inputs)

| Function | Question it answers |
|---|---|
| `get_latest_snapshot()` | What is each city's AQI right now? (3D map) |
| `get_city_kpis()` | Avg/max PM2.5 and % hours above threshold (KPI cards) |
| `get_daily_summary()` | Daily averages per city over the last N days |
| `get_rolling_pm25()` | 24-hour trailing average (window frame) |
| `get_hour_of_day_profile()` | Which clock hour is worst? |
| `get_wind_vs_pm25()` | Does wind clean the air? (3D weather axis) |
| `get_alert_candidates()` | Which cities cross the alert threshold? (Phase 4) |

Real results from the 1,296-row load:

- **Delhi: 55.1%** of hours above AQI 200 (mean PM2.5 130.2, max 245.9)
- **Mumbai: 21.8%**; Pune, Hyderabad, Bengaluru, Chennai: 0%
- Delhi PM2.5 by wind band: **157.0** (0-2 km/h) → **140.1** (2-5) → **97.5** (5-10)
- Delhi worst hours: **02:00-03:00 and 17:00-18:00** (~166 ug/m3), best **10:00** (61.4)

## Data source

Open-Meteo — free for non-commercial use, no API key required:
<https://open-meteo.com/en/docs/air-quality-api>

# UrbanPulse 2.0 (3D)

Live Indian city air-quality (AQI) forecaster, email alerting and interactive
3D WebGL dashboard. 100% Python, 100% free stack.

> **Status: Phase 5 complete — ingestion, SQLite, the forecaster, 6-hourly
> automation with email alerts and the 3D Streamlit dashboard.** Next: deploy
> to Streamlit Community Cloud, then turn this into the recruiter-ready README
> (architecture diagram, measured metrics, 3D screenshots).

## Planned stack (all free / open-source)

| Layer | Tool |
|---|---|
| Live data | Open-Meteo Air Quality + Weather API (no API key) |
| Storage | SQLite (`data/urbanpulse.db`) |
| ML | scikit-learn — Linear Regression vs Random Forest |
| 3D dashboard | Streamlit + PyDeck (WebGL) + Plotly 3D |
| Automation | GitHub Actions (cron) + email alerts over SMTP (Python stdlib) |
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
│   ├── features.py      # lag + weather features        [done]
│   ├── train.py         # train / evaluate / save       [done]
│   ├── alerts.py        # email alerts (SMTP) + simulator [done]
│   └── forecast.py      # recursive 24h forecast        [done]
├── tests/
│   ├── conftest.py      # puts the project root on sys.path
│   ├── test_ingest.py   # 27 offline tests + 1 opt-in live test
│   ├── test_db.py       # 33 tests: schema, dedupe, analytics
│   ├── test_features.py # 24 tests: lags, leakage guards, time split
│   ├── test_train.py    # 22 tests: metrics maths, training, artifacts
│   ├── test_alerts.py   # 55 tests: threshold, cooldown, email, workflow
│   └── test_forecast.py # 13 tests: rebuilt features, recursion, clipping
├── .github/workflows/pipeline.yml   # 6-hourly ingest -> load -> train -> alert
├── .env.example         # which secrets to create (never commit .env)
├── .streamlit/          # committed dark theme for the dashboard
├── app.py               # Streamlit 3D dashboard        [done]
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

## Phase 3 — PM2.5 forecaster (done)

```bash
python -m src.train                     # train all six cities -> models/
python -m src.train --cities Delhi      # one city
python -m pytest                        # 107 tests
```

### The two rules that make the score honest

1. **No leakage.** For the row at hour `t`, every feature uses data from `t` or
   earlier (lags `shift(+n)`, rolling windows ending *at* `t`, weather at `t`).
   The target is `pm2_5.shift(-1)` — the **future** value.
2. **No shuffling.** The last 20% of the timeline is never seen during
   training. Delhi: trained on `2026-11-23 00:00 → 11-29 08:00` (153 rows),
   tested on `2026-11-29 09:00 → 11-30 22:00` (38 rows).

### 18 features

| Group | Columns |
|---|---|
| Lags | `pm2_5_lag_1, _2, _3, _6, _12, _24` |
| Rolling trend | `pm2_5_roll_3, _6, _24` (window ends at the current hour) |
| Momentum | `pm2_5_diff_1, _3` |
| Weather at forecast time | `temperature_2m, relative_humidity_2m, wind_speed_10m, precipitation, surface_pressure` |
| Cyclical hour of the target | `hour_sin, hour_cos` |

### Measured results (real 1,296-row database, 1-hour-ahead forecasts)

| City | Best model | MAE | RMSE | Persistence MAE | Persistence RMSE | RMSE better |
|---|---|---|---|---|---|---|
| Chennai | Linear Regression | **0.58** | **0.86** | 1.83 | 2.38 | 64.1% |
| Pune | Linear Regression | **1.86** | **2.13** | 2.67 | 3.11 | 31.6% |
| Bengaluru | Random Forest | **2.72** | **3.26** | 2.82 | 3.95 | 17.5% |
| Hyderabad | Linear Regression | **2.50** | **4.70** | 5.44 | 8.10 | 42.0% |
| Mumbai | Linear Regression | **3.59** | **4.73** | 6.53 | 9.22 | 48.7% |
| Delhi | Linear Regression | **7.72** | **9.89** | 30.11 | 37.81 | 73.8% |

Delhi detail: Linear Regression R² **0.967** vs Random Forest R² 0.915
(MAE 7.72 vs 13.31). Bengaluru was the one city where the forest won
(RMSE 3.26 vs 3.98, R² 0.549 vs 0.328).

### Why Linear Regression wins on most cities here

That is a real finding, not a bug, and it is worth saying out loud in an
interview:

- With only **7 days** of history the forest has ~150 training rows — far too
  few to learn the smooth response surface it is designed for.
- A random forest **cannot extrapolate**: it predicts inside the range of
  targets it has seen. During a Delhi spike above 245 it can only repeat the
  highest value in its leaves, while the linear model keeps climbing.
- Pollution reacts near-linearly to the wind and to the last hour's value, so
  the simple model already captures most of the signal.

As history grows (the GitHub Action adds data every 6 hours), the forest's
advantage should widen — which is exactly what `metrics.json` lets you watch
over time instead of guessing.

### Limitations (stated honestly, not hidden)

- The test window is **38 rows (~1.5 days)**. A week of data is enough to build
the pipeline, not enough for a confident seasonal model.
- This is a **1-hour-ahead** forecaster. The dashboard's 24-hour chart will use
it recursively, and error compounds with distance.
- No holiday/Diwali/stubble-burning calendar features yet.
- Model selection uses RMSE on a single small test window; a rolling-origin
backtest is the correct next step once months of data exist.

## Phase 4 — 6-hourly automation + email alerts (done)

### What runs automatically

`.github/workflows/pipeline.yml` runs every 6 hours (`0 */6 * * *`) and on
manual dispatch, in this order:

1. `python -m src.ingest` — fetch the last 7 days for six cities
2. `python -m src.db` — load into SQLite (`INSERT OR IGNORE`, so overlap is free)
3. `python -m src.train` — retrain both models, rewrite `models/metrics.json`
4. `python -m src.alerts` — email if any city is above AQI 200
5. Upload `data/urbanpulse.db` + `metrics.json` as a workflow artifact

**Runners are ephemeral**, so the database and models are restored from the
Actions cache (`urbanpulse-state-*`) instead of being committed to Git. If the
cache is ever evicted, the next run simply starts empty and the 7-day ingestion
window refills the database by itself — recovery needs no manual step.

### Try it locally, without spamming anyone

```bash
python -m src.alerts --dry-run                         # real data, nothing sent
python -m src.alerts --simulate-aqi 285 --simulate-city Delhi   # no DB, no network
python -m src.alerts --require-credentials             # exit 2 if secrets are missing
```

Actual dry-run output on the real database:

```
[DRY RUN] Nothing will be sent.
URBANPULSE AIR QUALITY ALERT
Generated: 2026-11-29 14:40 UTC
Threshold: AQI above 200

Delhi      AQI 228  Poor         PM2.5  156.5 ug/m3
           latest reading 2026-11-30T23:00:00Z

1 of 6 tracked cities above the threshold.
Source: Open-Meteo (free) | urbanpulse-3d
```

### The two rules that keep alerts useful

- **Cooldown, not spam.** A successful send is logged in `alerts_sent`, and
  that city is suppressed for `ALERT_COOLDOWN_HOURS` (6). One polluted day
  produces a handful of messages, not 28.
- **Failures don't silence you.** A failed delivery is logged with status
  `failed` and deliberately does **not** start a cooldown, so a network blip
  cannot swallow the next real alert.

Dry runs never write to `alerts_sent` — testing can never create a false
cooldown. Verified: after a dry run, simulator and credentials-free run, the
`alerts_sent` table still had **0 rows**.

### Setting up email alerts (5 minutes, free)

Alerts are sent over SMTP with Python's built-in `smtplib`, so there is no
mail service to sign up for and no extra library in `requirements.txt`.

1. Google Account → **Security** → turn on **2-Step Verification**.
2. Google Account → **Security** → **App passwords** → create one named
   `UrbanPulse`; Google shows 16 characters like `abcd efgh ijkl mnop`.
3. Locally: copy `.env.example` to `.env` and set (remove the spaces from the
   app password — Gmail prints it in four groups):

   ```
   ALERT_EMAIL_FROM=you@gmail.com
   ALERT_EMAIL_TO=you@gmail.com
   ALERT_EMAIL_PASSWORD=abcdefghijklmnop
   ```

4. For CI: GitHub → **Settings → Secrets and variables → Actions → New
   repository secret**, add the same three names. Only add
   `ALERT_SMTP_HOST` / `ALERT_SMTP_PORT` if you are **not** on Gmail port 465
   (Outlook and most others use 587, which switches the code to STARTTLS).

Never use your normal account password: an app password can be revoked on its
own and does not expose your Google account. `.env` is git-ignored, and the
password is never read by the dashboard.

Until the secrets exist, the workflow falls back to `--simulate-aqi 285`, so a
fresh clone gets a **green** run with a visible sample alert instead of a
confusing red X. Scheduled workflows only run on the default branch, so merge
before expecting the cron to fire.

## Data source

Open-Meteo — free for non-commercial use, no API key required:
<https://open-meteo.com/en/docs/air-quality-api>

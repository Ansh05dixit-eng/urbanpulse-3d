# UrbanPulse 2.0 (3D)

Live Indian city air-quality (AQI) forecaster, email alerting and interactive
3D WebGL dashboard. 100% Python, 100% free stack.

> **Status: Phases 1-5 complete, Phase 6 deployment prepared.** Ingestion,
> SQLite, the forecaster, 6-hourly email alerts, the 3D dashboard, and the
> cold-start bootstrap that lets a fresh container host itself. This README
> becomes the recruiter-ready version in Phase 7 (architecture diagram,
> measured metrics, 3D screenshots).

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
├── data/                # SQLite + reports (git-ignored) + committed seed CSV
├── models/              # trained model artifacts      (git-ignored)
├── scripts/             # setup + one-off run helpers
├── src/
│   ├── config.py        # paths, 6 cities, AQI bands    [done]
│   ├── ingest.py        # Open-Meteo downloader         [done]
│   ├── db.py            # SQLite schema + queries       [done]
│   ├── features.py      # lag + weather features        [done]
│   ├── train.py         # train / evaluate / save       [done]
│   ├── alerts.py        # email alerts (SMTP) + simulator [done]
│   ├── forecast.py      # recursive 24h forecast        [done]
│   └── bootstrap.py     # cold-start seed + training    [done]
├── tests/
│   ├── conftest.py      # puts the project root on sys.path
│   ├── test_ingest.py   # 33 offline tests + 1 opt-in live test
│   ├── test_db.py       # 33 tests: schema, dedupe, analytics
│   ├── test_features.py # 25 tests: lags, leakage guards, time split
│   ├── test_train.py    # 22 tests: metrics maths, training, artifacts
│   ├── test_alerts.py   # 55 tests: threshold, cooldown, email, workflow
│   ├── test_forecast.py # 13 tests: rebuilt features, recursion, clipping
│   └── test_bootstrap.py# 15 tests: seed export, cold start, live refresh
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
python -m pytest                            # 33 offline tests (~2s)
URBANPULSE_LIVE=1 python -m pytest -m live  # 1 test against the real API
```

Each run writes `data/raw_air_quality.csv` (git-ignored): one row per
city-hour with 12 measurements (7 pollutants/AQI + 5 weather variables).

The last real run produced **1,104 rows, 6/6 cities, 0 missing values**,
covering 2026-11-22 00:00 → 2026-11-29 15:00 UTC. Only **observations** are
kept: the API also returns forecast hours, and `ingest.drop_future_rows()` cuts
the payload at the current hour, so a prediction can never be shown or alerted
on as if it had been measured.

| city | mean PM2.5 (ug/m3) | mean US AQI | mean humidity (%) | mean wind (km/h) |
|---|---|---|---|---|
| Delhi | 123.7 | 204.3 | 64.8 | 4.1 |
| Mumbai | 64.8 | 171.8 | 50.4 | 7.3 |
| Pune | 45.1 | 125.2 | 49.5 | 4.9 |
| Hyderabad | 28.8 | 90.5 | 64.8 | 6.9 |
| Bengaluru | 18.7 | 71.4 | 72.0 | 9.9 |
| Chennai | 17.9 | 66.2 | 79.5 | 9.4 |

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
- **Forecast hours are discarded** — `past_days` + `forecast_days` return
  observations *and* predictions on purpose (that is how one endpoint serves
  both products). Everything stamped after the current hour is dropped, so
  "latest" always means measured. The last run dropped 8 forecast hours per
  city and kept 184 observed hours.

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
| 1 (empty DB) | 1,104 | 1,104 | 0 | 1,104 |
| 2 (same CSV) | 1,104 | **0** | 1,104 | 1,104 |

### Self-healing databases

Ingestion drops forecast hours, but a database written **before** that fix — or
the copy the GitHub Action restores from its Actions cache — still contains
them. So the loader prunes on every run: `db.prune_future_readings()` deletes
rows stamped after the current hour, and `load_csv()` reports the count as
`rows_pruned`. Nothing is left to fix by hand, and no cache purge is required.

Verified on a copy of the pre-fix database (1,296 rows, latest
`2026-11-30T23:00:00Z`, 192 forecast hours stored) — one `python -m src.db`
run:

| | Before | After |
|---|---|---|
| readings | 1,296 | **1,104** |
| latest row | `2026-11-30T23:00:00Z` (future) | `2026-11-29T15:00:00Z` (observed) |
| rows after the current hour | 192 | **0** |
| Delhi alert candidate | AQI 228 from a forecast hour | AQI 225 from the observed hour |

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

Real results from the 1,104-row load:

- **Delhi: 47.3%** of hours above AQI 200 (mean PM2.5 123.7, max 245.9)
- **Mumbai: 20.7%**; Pune, Hyderabad, Bengaluru, Chennai: 0%
- Delhi PM2.5 by wind band: **156.7** (0-2 km/h) → **132.0** (2-5) → **97.5** (5-10)
- Delhi worst hours: **02:00-03:00** (~164 ug/m3) and **15:00** (151.6), best **10:00** (61.2)

## Phase 3 — PM2.5 forecaster (done)

```bash
python -m src.train                     # train all six cities -> models/
python -m src.train --cities Delhi      # one city
python -m pytest                        # 196 tests, 1 skipped
```

### The two rules that make the score honest

1. **No leakage.** For the row at hour `t`, every feature uses data from `t` or
   earlier (lags `shift(+n)`, rolling windows ending *at* `t`, weather at `t`).
   The target is `pm2_5.shift(-1)` — the **future** value.
2. **No shuffling.** The last 20% of the timeline is never seen during
   training. Delhi: trained on `2026-11-23 00:00 → 11-28 06:00` (127 rows),
   tested on `2026-11-28 07:00 → 11-29 14:00` (32 rows).

### 18 features

| Group | Columns |
|---|---|
| Lags | `pm2_5_lag_1, _2, _3, _6, _12, _24` |
| Rolling trend | `pm2_5_roll_3, _6, _24` (window ends at the current hour) |
| Momentum | `pm2_5_diff_1, _3` |
| Weather at forecast time | `temperature_2m, relative_humidity_2m, wind_speed_10m, precipitation, surface_pressure` |
| Cyclical hour of the target | `hour_sin, hour_cos` |

### Measured results (real 1,104-row database, 1-hour-ahead forecasts)

| City | Best model | MAE | RMSE | Persistence MAE | Persistence RMSE | RMSE better |
|---|---|---|---|---|---|---|
| Chennai | Linear Regression | **2.51** | **3.62** | 2.98 | 4.66 | 22.2% |
| Pune | Linear Regression | **2.01** | **2.34** | 3.53 | 4.85 | 51.8% |
| Bengaluru | Linear Regression | **1.59** | **2.79** | 4.20 | 6.22 | 55.1% |
| Hyderabad | Random Forest | **2.34** | **2.85** | 2.58 | 3.35 | 15.1% |
| Mumbai | Linear Regression | **3.92** | **6.97** | 5.66 | 9.26 | 24.7% |
| Delhi | Linear Regression | **5.56** | **7.00** | 26.75 | 34.52 | 79.7% |

Delhi detail: Linear Regression R² **0.976** vs Random Forest R² 0.744
(MAE 5.56 vs 18.44). Hyderabad was the one city where the forest won
(RMSE 2.85 vs 3.51, R² 0.752 vs 0.622).

### Why Linear Regression wins on most cities here

That is a real finding, not a bug, and it is worth saying out loud in an
interview:

- With only **7 days** of history the forest has ~130 training rows — far too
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

- The test window is **32 rows (~1.3 days)**. A week of data is enough to build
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

The cached copy is **self-healing** too. Step 2 of every run loads the CSV
through `db.load_csv()`, which prunes rows stamped after the current hour, so a
database cached before the forecast-hour fix is cleaned on the very next run —
scheduled or manual. There is no cache key to bump and no file to delete; to
heal it right away, run the workflow once from the Actions tab.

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
Generated: 2026-11-29 15:18 UTC
Threshold: AQI above 200

Delhi      AQI 225  Poor         PM2.5  216.1 ug/m3
           latest reading 2026-11-29T15:00:00Z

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

## Phase 5 — 3D dashboard (done)

`app.py` is one Streamlit page: a PyDeck extruded-column AQI map, a Plotly 3D
wind × humidity × PM2.5 cloud (one dot per city-hour), KPI cards with CSS 3D
depth, a city ranking table, a recursive 24-hour forecast with the measured MAE
printed beside it, an offline alert simulator and a CSV export.

```bash
streamlit run app.py --server.address 127.0.0.1     # http://127.0.0.1:8501
python -m src.forecast --city Delhi --horizon 24    # the same forecast in a terminal
```

The 24-hour curve feeds the 1-hour model its own predictions (`src/forecast.py`):
the 18 features are rebuilt at every step from the growing history, weather is
held at the last observed hour, and predictions are clipped to the physical
range. Error compounds with distance, so the page prints the model's measured
test-window MAE next to the chart instead of hiding it.

## Phase 6 — deployment (Streamlit Community Cloud)

### The problem: Git deliberately has no database and no models

`data/*.db` and `models/*.joblib` are git-ignored, so a fresh clone — exactly
what Streamlit Community Cloud builds — has nothing to draw.

### The solution: one committed seed + cold-start provisioning

`data/seed_readings.csv` (1,104 rows, 98 KB, six cities, 2026-11-22 00:00 →
2026-11-29 15:00 UTC — observations only) is the only data file in Git. On the first page load
`src/bootstrap.py`:

1. sees the database is empty → loads the seed through the same Phase 2 loader
   (`INSERT OR IGNORE`, so repeating it can never duplicate rows);
2. sees no `models/pm25_*.joblib` → retrains all six cities from SQLite;
3. hands a ready database to the dashboard.

Measured in a genuinely empty folder (no database, no models):

| Step | Result |
|---|---|
| seed rows loaded | 1,104 (6 cities, 0 rejected) |
| models trained | 6 / 6, `metrics.json` rewritten |
| latest reading in the fresh container | 2026-11-29T15:00:00Z — never a forecast hour |
| Delhi model after retrain | linear regression, MAE **5.56** — identical to Phase 3 |
| 3-hour forecast | 225.32 → 222.22 → 206.97 ug/m3 |

```bash
python -m src.bootstrap                 # what the hosted app runs on first load
python -m src.bootstrap --export-seed   # refresh the committed snapshot after new data
python -m src.bootstrap --refresh       # pull live Open-Meteo data, then retrain
```

A warm container skips both steps because the files already exist. `--refresh`
is also a sidebar button, because a demo that claims to be live should be able
to prove it on demand.

### Deploy it

1. Repository is already on GitHub: `Ansh05dixit-eng/urbanpulse-3d` (public).
2. Open <https://share.streamlit.io> → **Sign in with GitHub**.
3. **Create app** → **Deploy a public app from GitHub**.
4. Repository `Ansh05dixit-eng/urbanpulse-3d`, branch `main`, main file path `app.py`.
5. **Advanced settings** → Python **3.11** (matches the pinned wheels in `requirements.txt`).
6. **Deploy**. The build installs the ten pinned packages, then the container
   seeds and trains once — expect 2-4 minutes.
7. Check in an incognito window: map renders, drag rotates it, the forecast
   changes with the city dropdown, CSV downloads.

No secrets are needed to deploy: the dashboard only reads, and email sending
happens in the GitHub Action. The container filesystem is ephemeral, so after a
reboot the app repeats the cold start — which is why the seed is committed.

## Data source

Open-Meteo — free for non-commercial use, no API key required:
<https://open-meteo.com/en/docs/air-quality-api>

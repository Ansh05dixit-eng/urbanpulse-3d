# UrbanPulse — architecture

One picture of every hop, from a free public API to a pixel on a recruiter's
screen. Nothing here is decorative: each box is a file you can open.

```mermaid
flowchart LR
    API["Open-Meteo API<br/>air quality + weather<br/>free, no key"] -->|"hourly JSON"| ING["src/ingest.py<br/>validate, drop forecast hours"]
    ING -->|"INSERT OR IGNORE"| DB[("SQLite<br/>data/urbanpulse.db<br/>cities, readings, ingest_runs, alerts_sent")]
    DB --> FEAT["src/features.py<br/>18 causal features<br/>lags, rolling means, weather, hour of day"]
    FEAT --> TRAIN["src/train.py<br/>Linear Regression vs Random Forest<br/>vs naive persistence"]
    TRAIN --> MODELS["models/pm25_*.joblib<br/>models/metrics.json"]
    DB --> ALERT["src/alerts.py<br/>AQI over 200, 6-hour cooldown"]
    ALERT --> MAIL["Email over SMTP<br/>Gmail app password<br/>lives in GitHub secrets"]
    DB --> APP["app.py<br/>Streamlit dashboard"]
    MODELS --> APP
    APP --> MAP["PyDeck<br/>3D AQI columns"]
    APP --> CLOUD["Plotly<br/>3D weather cloud"]
    APP --> FC["src/forecast.py<br/>recursive 24-hour forecast"]
    CRON["GitHub Actions<br/>cron 0 */6 * * *"] -.->|"runs steps 1-11"| ING
    CRON -.->|"restore / save"| DB
    CRON -.->|"sends the email"| MAIL
    HOST["Streamlit Community Cloud"] -->|"first page load"| BOOT["src/bootstrap.py<br/>cold-start provisioning"]
    BOOT -->|"committed seed CSV"| DB
    BOOT -->|"retrain if .joblib missing"| MODELS
```

## The same thing in a table

| Hop | File | What it does | Why it exists |
|---|---|---|---|
| Pull | `src/ingest.py` | Fetches Open-Meteo air quality + weather for 6 cities, validates ranges, drops any row stamped after the current hour | A forecast hour in a table of *measurements* is a lie the whole pipeline would repeat |
| Store | `src/db.py` | Normalised SQLite: `cities` (1 row per city), `readings` (hourly facts), `ingest_runs` (audit), `alerts_sent` (cooldown log) | `INSERT OR IGNORE` + `UNIQUE(city_id, observed_at)` makes every rerun safe; deleting a forecast row needs no migration |
| Features | `src/features.py` | 18 features per row: 6 lags, 3 rolling means, 1 difference, 4 weather, pressure, hour sin/cos | Every feature is *past-only* (`shift(+n)`), so the model can never peek at the answer |
| Train | `src/train.py` | Time-ordered 80/20 split, Linear Regression vs Random Forest vs naive persistence, scored on MAE/RMSE/R²/MAPE/bias | The baseline is the point: "better than guessing tomorrow = today" is the only claim that survives a recruiter's question |
| Alert | `src/alerts.py` | Cities over AQI 200, one email per city per 6 hours, `--dry-run` and `--simulate-aqi` for rehearsal | Alerting without a cooldown table becomes a spam generator the first time a fire spikes |
| Serve | `app.py` | One Streamlit page: PyDeck 3D map, Plotly 3D cloud, KPI cards, ranking, 24-hour forecast, CSV export | The screenshot has to be the same thing as the running system, not a mock |
| Forecast | `src/forecast.py` | Runs the 1-hour model 24 times, rebuilding features from its own predictions | Honest long-horizon forecasting without training 24 models |
| Automate | `.github/workflows/pipeline.yml` | Every 6 hours: ingest → load → train → check thresholds → email → cache the database and models | Portfolio projects that only run when the author remembers are demos; this one has a heartbeat |
| Host | `src/bootstrap.py` | Empty container? Load the committed seed, retrain the 6 models, hand back a ready database | Git must not carry binaries, but a hosted demo must not be empty either |

## Three decisions a reviewer usually asks about

**1. Why a time split and not `train_test_split(shuffle=True)`?**
Shuffling lets a model see 3 p.m. while predicting 2 p.m. of the same day, so
the score flatters the model. Here the last 20% of the timeline is untouched:
127 training rows and 32 test rows per city, split at `2026-11-28 07:00 UTC`.

**2. Why does Linear Regression beat Random Forest on five of six cities?**
With ~127 training rows per city and a target that is mostly "the level a few
hours ago", a tree ensemble memorises noise. Hyderabad is the exception (RF
wins, and its top features are `pm2_5_roll_3` at 62% and `pm2_5_lag_1` at 26%).
The pipeline keeps both and publishes the winner per city in `metrics.json`
instead of hiding the losing model.

**3. Why commit a seed CSV but not the database?**
`data/seed_readings.csv` is 1,104 rows and 98 KB — small, diffable, and the only
thing a fresh container needs to have real numbers on screen. The database and
the `.joblib` files are rebuilt from it in about 12 seconds, so committing them
would add megabytes of binary churn to every commit for no benefit.

## Free-stack ledger

| Need | Choice | Cost |
|---|---|---|
| Data | Open-Meteo air quality + weather API | ₹0, no key |
| Storage | SQLite (stdlib `sqlite3`) | ₹0 |
| Modelling | scikit-learn | ₹0 |
| Automation | GitHub Actions on a public repo | ₹0 |
| Email | Python `smtplib` + a Gmail app password | ₹0 |
| Hosting | Streamlit Community Cloud | ₹0 |
| Maps | PyDeck + CARTO basemap, Plotly | ₹0, no token |

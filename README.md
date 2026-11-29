# UrbanPulse 2.0 (3D)

Live Indian city air-quality (AQI) forecaster, health-alert bot and interactive
3D WebGL dashboard. 100% Python, 100% free stack.

> **Status: Phase 1 complete — environment + live data ingestion.**
> Later phases add SQLite, the ML forecaster, Telegram alerts, the 3D dashboard
> and deployment. This README becomes the recruiter-ready version in Phase 7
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
│   ├── db.py            # SQLite schema + queries       (Phase 2)
│   ├── features.py      # lag + weather features        (Phase 3)
│   ├── model.py         # train / evaluate / save       (Phase 3)
│   └── alerts.py        # Telegram alerts               (Phase 4)
├── tests/
│   ├── conftest.py      # puts the project root on sys.path
│   └── test_ingest.py   # 27 offline tests + 1 opt-in live test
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

## Data source

Open-Meteo — free for non-commercial use, no API key required:
<https://open-meteo.com/en/docs/air-quality-api>

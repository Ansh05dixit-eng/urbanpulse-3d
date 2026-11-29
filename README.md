# UrbanPulse 2.0 (3D)

Live Indian city air-quality (AQI) forecaster, health-alert bot and interactive
3D WebGL dashboard. 100% Python, 100% free stack.

> **Status: Phase 0 — environment, folder structure and GitHub setup.**
> This README is intentionally short for now; it becomes the recruiter-ready
> version in Phase 7 (architecture diagram, measured metrics, screenshots).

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
│   ├── config.py        # paths, 6 cities, AQI bands   (Phase 0)
│   ├── ingest.py        # Open-Meteo downloader        (Phase 1)
│   ├── db.py            # SQLite schema + queries      (Phase 2)
│   ├── features.py      # lag + weather features       (Phase 3)
│   ├── model.py         # train / evaluate / save      (Phase 3)
│   └── alerts.py        # Telegram alerts              (Phase 4)
├── tests/               # pytest suite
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

## Data source

Open-Meteo — free for non-commercial use, no API key required:
<https://open-meteo.com/en/docs/air-quality-api>

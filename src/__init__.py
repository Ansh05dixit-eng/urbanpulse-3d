"""UrbanPulse 2.0 (3D) source package.

Modules are added phase by phase:
    config.py   <- Phase 0  (paths, cities, thresholds)  [exists now]
    ingest.py   <- Phase 1  (Open-Meteo API download)
    db.py       <- Phase 2  (SQLite schema + queries)
    features.py <- Phase 3  (lag/weather feature engineering)
    model.py    <- Phase 3  (Linear Regression vs Random Forest)
    alerts.py   <- Phase 4  (Telegram bot)
"""

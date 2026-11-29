"""UrbanPulse source package.

Modules are added phase by phase:
    config.py     <- Phase 0  (paths, cities, thresholds)
    ingest.py     <- Phase 1  (Open-Meteo API download)
    db.py         <- Phase 2  (SQLite schema + queries)
    features.py   <- Phase 3  (lag/weather feature engineering)
    train.py      <- Phase 3  (Linear Regression vs Random Forest)
    alerts.py     <- Phase 4  (email alerts over SMTP)
    forecast.py   <- Phase 5  (recursive 24h forecast)
    bootstrap.py  <- Phase 6  (cold start: seed SQLite, train missing models)
"""

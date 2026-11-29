"""Central configuration for UrbanPulse 2.0 (3D).

WHY THIS FILE EXISTS
--------------------
In real jobs you never hard-code a city name, a file path or an API URL inside
five different scripts. You keep every "setting" in ONE place and import it.
When Delhi's coordinates or an alert threshold change, you edit this file only.

Everything below is plain Python data - no terminal, no SQL needed to read it.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------------------------------
# BASE_DIR is the project root folder (the one containing this "src" folder).
# Path(__file__) is this file; .parent is "src"; .parent.parent is the project.
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"        # SQLite database + generated CSV reports
MODELS_DIR = BASE_DIR / "models"    # saved .joblib model files
DB_PATH = DATA_DIR / "urbanpulse.db"

# --------------------------------------------------------------------------
# 2. THE SIX CITIES WE TRACK
# --------------------------------------------------------------------------
# Latitude/longitude are needed by Open-Meteo (it returns data for a point on
# the globe) and by PyDeck (it draws the 3D column at that point).
CITIES = {
    "Delhi":     {"lat": 28.6139, "lon": 77.2090, "state": "Delhi"},
    "Mumbai":    {"lat": 19.0760, "lon": 72.8777, "state": "Maharashtra"},
    "Bengaluru": {"lat": 12.9716, "lon": 77.5946, "state": "Karnataka"},
    "Pune":      {"lat": 18.5204, "lon": 73.8567, "state": "Maharashtra"},
    "Hyderabad": {"lat": 17.3850, "lon": 78.4867, "state": "Telangana"},
    "Chennai":   {"lat": 13.0827, "lon": 80.2707, "state": "Tamil Nadu"},
}

# --------------------------------------------------------------------------
# 3. OPEN-METEO API ENDPOINTS (free, no API key ever)
# --------------------------------------------------------------------------
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

# Which hourly columns we ask the air-quality API for.
AIR_QUALITY_HOURLY = [
    "pm2_5",            # fine particles (the health-critical pollutant)
    "pm10",             # coarse particles
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
    "us_aqi",           # AQI computed with the US EPA scale
]

# Which hourly columns we ask the weather API for (these become ML features).
WEATHER_HOURLY = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "precipitation",
    "surface_pressure",
]

# --------------------------------------------------------------------------
# 4. NETWORK RELIABILITY SETTINGS  (used from Phase 1 onwards)
# --------------------------------------------------------------------------
REQUEST_TIMEOUT = 20    # seconds to wait before giving up on one HTTP call
MAX_RETRIES = 3         # how many times to retry a failed call
RETRY_BACKOFF = 2.0     # wait 2s, then 4s, then 8s between retries

# --------------------------------------------------------------------------
# 5. FORECASTING SETTINGS (used from Phase 3 onwards)
# --------------------------------------------------------------------------
FORECAST_HORIZON = 24   # we predict the next 24 hours
LAG_HOURS = [1, 2, 3, 6, 12, 24]   # "value N hours ago" features
TEST_FRACTION = 0.2     # last 20% of the timeline is the test set (time-based!)

# --------------------------------------------------------------------------
# 6. CPCB AQI BANDS + ALERT THRESHOLD
# --------------------------------------------------------------------------
# India's Central Pollution Control Board categories. AQI is 0-500.
AQI_BANDS = [
    (0, 50, "Good", "#00b050"),
    (51, 100, "Satisfactory", "#92d050"),
    (101, 200, "Moderate", "#ffc000"),
    (201, 300, "Poor", "#ff6600"),
    (301, 400, "Very Poor", "#c00000"),
    (401, 500, "Severe", "#7030a0"),
]

# The Telegram bot only speaks up when a city crosses this value (Phase 4).
ALERT_AQI_THRESHOLD = 200

# PM2.5 (µg/m³) that the WHO considers the safe 24-hour limit.
PM25_WHO_LIMIT = 15.0


def aqi_band(aqi_value: float) -> str:
    """Return the CPCB category name for an AQI number.

    Example: aqi_band(245) -> "Poor"
    Values outside 0-500 are clamped so the function can never crash on
    a weird API response - a small robustness habit that matters in production.
    """
    if aqi_value is None:
        return "Unknown"
    value = max(0.0, min(float(aqi_value), 500.0))
    for low, high, name, _colour in AQI_BANDS:
        if low <= value <= high:
            return name
    return "Severe"


def aqi_colour(aqi_value: float) -> str:
    """Return the hex colour used on the 3D map for an AQI number."""
    if aqi_value is None:
        return "#808080"
    value = max(0.0, min(float(aqi_value), 500.0))
    for low, high, _name, colour in AQI_BANDS:
        if low <= value <= high:
            return colour
    return "#7030a0"

"""Phase 5b - the interactive 3D dashboard (100% Python, zero cost).

WHY THIS FILE EXISTS
--------------------
Phases 1-4 built a data pipeline nobody can see. A recruiter will not read
src/train.py; they will open this page and decide in ten seconds whether the
project is real. So this is the portfolio surface: a WebGL 3D map, a 3D
weather-vs-pollution cloud, a 24-hour forecast and an alert rehearsal panel -
all rendered from the same SQLite database the cron job fills every 6 hours.

Everything on screen is a real measured number. Where something is a model
output that can be wrong, the page says so and prints the measured error.

WHERE THE DATA COMES FROM
-------------------------
    data/urbanpulse.db   (Phase 2, filled by the GitHub Action every 6 hours)
    models/pm25_*.joblib (Phase 3, retrained in the same job)

Run it locally:
    streamlit run app.py --server.address 127.0.0.1

Streamlit re-runs this whole file on every widget change, so the expensive
database reads are wrapped in @st.cache_data with a short TTL: you get instant
interactions without hammering SQLite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from src import alerts, bootstrap, config, db, forecast, train

# A dark CARTO basemap needs no Mapbox token, so the free budget stays free.
CARTO_DARK = "https://basemaps.cartocdn.com/gl/dark-matter-nolabels-gl-style/style.json"

# Timestamps are stored in UTC. pandas' tz database is not guaranteed on
# Windows, so we shift by a fixed +05:30 offset instead of asking for
# "Asia/Kolkata" - identical result for India, no extra dependency.
IST_OFFSET = pd.Timedelta(hours=5, minutes=30)

CACHE_SECONDS = 300   # refresh at most every 5 minutes; cron only writes 4x/day


# --------------------------------------------------------------------------
# 1. Styling: 3D depth without a single line of JavaScript
# --------------------------------------------------------------------------
PAGE_CSS = """
<style>
    .block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1400px; }

    .hero {
        perspective: 1200px;
        padding: 26px 30px;
        border-radius: 20px;
        background: radial-gradient(120% 140% at 0% 0%, #1c3350 0%, #0d1726 55%, #0a111c 100%);
        border: 1px solid rgba(120, 190, 255, 0.22);
        box-shadow: 0 30px 60px -28px rgba(0, 0, 0, 0.95),
                    inset 0 1px 0 rgba(255, 255, 255, 0.08);
        margin-bottom: 18px;
    }
    .hero h1 {
        margin: 0;
        font-size: 2.15rem;
        line-height: 1.15;
        letter-spacing: -0.5px;
        color: #f2f7ff;
        text-shadow: 0 2px 0 #0a111c, 0 12px 26px rgba(0, 140, 255, 0.35);
    }
    .hero p {
        margin: 10px 0 0;
        color: #9fb4cd;
        font-size: 0.95rem;
        max-width: 900px;
    }

    .badge-row { display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0 18px; }
    .badge {
        font-size: 0.76rem;
        letter-spacing: 0.3px;
        padding: 6px 11px;
        border-radius: 999px;
        color: #cfe4ff;
        background: rgba(28, 51, 80, 0.75);
        border: 1px solid rgba(120, 190, 255, 0.25);
        box-shadow: 0 6px 14px -8px rgba(0, 0, 0, 0.9);
    }
    .badge b { color: #ffffff; font-weight: 600; }

    /* KPI cards tilt back in 3D and lift towards the viewer on hover. */
    .kpi-card {
        perspective: 900px;
        transform: rotateX(7deg);
        transform-style: preserve-3d;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
        background: linear-gradient(160deg, #16263c 0%, #0e1a2b 100%);
        border: 1px solid rgba(120, 190, 255, 0.16);
        border-radius: 16px;
        padding: 16px 18px 14px;
        margin-bottom: 10px;
        box-shadow: 0 24px 42px -26px rgba(0, 0, 0, 0.95),
                    inset 0 1px 0 rgba(255, 255, 255, 0.06);
    }
    .kpi-card:hover {
        transform: rotateX(0deg) translateY(-5px);
        box-shadow: 0 30px 50px -20px rgba(0, 120, 255, 0.45);
    }
    .kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 1.1px;
        color: #8ba6c4;
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 700;
        line-height: 1.2;
        color: #ffffff;
        margin-top: 4px;
    }
    .kpi-unit { font-size: 0.82rem; font-weight: 500; color: #8ba6c4; margin-left: 6px; }
    .kpi-note { font-size: 0.78rem; color: #93a9c2; margin-top: 6px; }

    .panel-title {
        font-size: 1.05rem;
        font-weight: 650;
        color: #e8f2ff;
        margin: 26px 0 2px;
    }
    .panel-note { font-size: 0.82rem; color: #8ba6c4; margin-bottom: 8px; }
    .section-rule { height: 1px; background: linear-gradient(90deg, rgba(120,190,255,0.35), transparent); margin: 22px 0 4px; }
    footer { visibility: hidden; }
</style>
"""


# --------------------------------------------------------------------------
# 2. Data access (cached, each call opens and closes its own connection)
# --------------------------------------------------------------------------
@st.cache_data(ttl=CACHE_SECONDS, show_spinner="Reading SQLite ...")
def load_dashboard(window_hours: int):
    """Everything the page needs in one round trip to the database."""
    connection = db.connect()
    try:
        db.init_db(connection)
        snapshot = db.get_latest_snapshot(connection)
        kpis = db.get_city_kpis(connection)
        cloud = db.get_recent_readings(connection, hours=window_hours)
        last_run = pd.read_sql_query(
            """
            SELECT started_at, finished_at, rows_inserted, rows_ignored, status
            FROM ingest_runs ORDER BY run_id DESC LIMIT 1
            """,
            connection,
        )
        alerts_sent = connection.execute(
            "SELECT COUNT(*) FROM alerts_sent WHERE status = 'sent'"
        ).fetchone()[0]
        rolling = {
            str(row["city"]): db.get_rolling_pm25(connection, str(row["city"]), 24)
            for _, row in snapshot.iterrows()
        }
    finally:
        connection.close()

    return snapshot, kpis, cloud, last_run, int(alerts_sent), rolling


@st.cache_data(ttl=CACHE_SECONDS, show_spinner="Forecasting 24 hours ...")
def load_forecast(city: str, horizon: int) -> pd.DataFrame:
    """Recursive forecast for one city (see src/forecast.py)."""
    connection = db.connect()
    try:
        return forecast.recursive_forecast(connection, city, horizon=horizon)
    finally:
        connection.close()


@st.cache_data(ttl=60, show_spinner=False)
def check_alerts_now(threshold: float) -> tuple[str, list[dict]]:
    """Dry-run the real alert logic: read the DB, format, never send."""
    connection = db.connect()
    try:
        db.init_db(connection)
        to_send, suppressed = alerts.select_alerts(connection, threshold=threshold)
    finally:
        connection.close()

    text = (
        alerts.build_alert_text(
            to_send, threshold=threshold, total_cities=len(config.CITIES)
        )
        if to_send
        else ""
    )
    return text, suppressed


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def load_metrics() -> dict:
    return train.load_metrics()


@st.cache_resource(
    show_spinner="First load: seeding SQLite and training six models (10-30 s) ..."
)
def load_bootstrap() -> dict:
    """One-time cold-start provisioning, kept for the life of the process.

    ``st.cache_resource`` (not ``cache_data``) is the right tool here: this has
    side effects - a database file and model files - and must run exactly once
    per container, not on every widget click. On Streamlit Community Cloud the
    container starts empty, so this loads data/seed_readings.csv and trains the
    six models before the first chart is drawn.
    """
    return bootstrap.ensure_ready()


# --------------------------------------------------------------------------
# 3. Small formatting helpers
# --------------------------------------------------------------------------
def to_ist(series: pd.Series) -> pd.Series:
    """UTC timestamps -> naive IST timestamps for display."""
    return pd.to_datetime(series, utc=True).dt.tz_localize(None) + IST_OFFSET


def hex_to_rgb(colour: str) -> list[int]:
    """'#ff6600' -> [255, 102, 0], the format pydeck wants."""
    value = colour.lstrip("#")
    return [int(value[index:index + 2], 16) for index in (0, 2, 4)]


def kpi_card(column, label: str, value: str, unit: str, note: str, accent: str) -> None:
    column.markdown(
        f"""
        <div class="kpi-card" style="border-top: 3px solid {accent}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}<span class="kpi-unit">{unit}</span></div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def panel(title: str, note: str) -> None:
    st.markdown(
        f'<div class="panel-title">{title}</div><div class="panel-note">{note}</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# 4. Page setup
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="UrbanPulse - Air quality",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(PAGE_CSS, unsafe_allow_html=True)

st.sidebar.markdown("### Controls")
window_hours = st.sidebar.slider(
    "History window for the 3D cloud (hours)", 24, 168, 72, 24,
    help="How many past hours of every city feed the wind x humidity x PM2.5 plot.",
)
horizon = st.sidebar.slider(
    "Forecast horizon (hours)", 6, 48, config.FORECAST_HORIZON, 6,
    help="The model predicts one hour at a time and feeds each prediction back in.",
)
if st.sidebar.button("Refresh from SQLite", width="stretch"):
    st.cache_data.clear()
    st.rerun()

if st.sidebar.button("Fetch live data + retrain", width="stretch"):
    with st.spinner("Calling Open-Meteo and retraining six models ..."):
        try:
            refresh_report = bootstrap.refresh_from_api()
        except Exception as exc:  # noqa: BLE001 - show the reason instead of crashing
            st.sidebar.error(f"Live refresh failed: {exc}")
        else:
            st.session_state["live_refresh_note"] = (
                f"Live refresh added {refresh_report['rows_inserted']} readings "
                f"(db now {refresh_report['readings']}) and retrained "
                f"{len(refresh_report['cities'])} models."
            )
            load_bootstrap.clear()
            st.cache_data.clear()
            st.rerun()
st.sidebar.caption(
    "Free stack: Open-Meteo API, SQLite, scikit-learn, PyDeck, Plotly and "
    "Streamlit. No paid keys anywhere."
)
with st.sidebar.expander("What the 3D view is showing"):
    st.write(
        "Each column is one city. Height and colour both come from the newest "
        "US AQI reading, so a taller orange column is worse air. Drag to rotate, "
        "right-drag to pan, scroll to zoom."
    )

st.markdown(
    """
    <div class="hero">
        <h1>UrbanPulse &mdash; Air quality command centre</h1>
        <p>
            Six Indian cities, hourly PM2.5, weather and a machine-learning
            forecast. A scheduled GitHub Action rebuilds the pipeline every
            6 hours; this page starts from a committed snapshot and can pull
            today's hours live from Open-Meteo on demand. Every number below
            is read straight from SQLite - none is typed by hand.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    setup = load_bootstrap()
except bootstrap.BootstrapError as exc:
    # The one failure a deployment can cause by itself: the committed seed CSV
    # was never committed (or was deleted). Show the reason and the fix, not a
    # raw Python traceback in front of a recruiter.
    st.error(
        "Cold start could not provision the database.\n\n"
        f"Reason: {exc}\n\n"
        "Fix: commit `data/seed_readings.csv` (see `python -m src.bootstrap --export`)."
    )
    st.stop()

snapshot, kpis, cloud, last_run, alerts_sent, rolling = load_dashboard(window_hours)

# --------------------------------------------------------------------------
# 5. Empty-database guard (a beginner's most common "it is broken" moment)
# --------------------------------------------------------------------------
if snapshot.empty:
    st.error(
        "The database has no readings yet, so there is nothing to draw.\n\n"
        "Run these three commands in the project folder, then press "
        "**Refresh from SQLite**:\n\n"
        "```\npython -m src.ingest\npython -m src.db\npython -m src.train\n```"
    )
    st.stop()

latest_utc = pd.to_datetime(snapshot["observed_at"]).max()
latest_ist = pd.Timestamp(latest_utc) + IST_OFFSET
run_note = (
    f"last load inserted {int(last_run.iloc[0]['rows_inserted'])} rows"
    if not last_run.empty
    else "no load logged"
)

if setup["database"]["status"] == "seeded":
    st.info(
        f"Cold start: SQLite was empty, so {setup['database']['readings']} readings "
        f"were loaded from `data/seed_readings.csv` and "
        f"{len(setup['models']['cities'])} models were trained. "
        "Use **Fetch live data + retrain** in the sidebar to pull the current week "
        "from Open-Meteo; the 6-hourly GitHub Action writes the durable copy."
    )

live_note = st.session_state.pop("live_refresh_note", None)
if live_note:
    st.success(live_note)

st.markdown(
    f"""
    <div class="badge-row">
        <span class="badge">SOURCE <b>Open-Meteo (free)</b></span>
        <span class="badge">LATEST READING <b>{latest_ist:%d %b %Y, %H:%M} IST</b></span>
        <span class="badge">CITIES <b>{len(snapshot)}</b></span>
        <span class="badge">SQLITE <b>{int(sum(len(frame) for frame in rolling.values()))} hourly rows in view</b></span>
        <span class="badge">ALERTS SENT <b>{alerts_sent}</b></span>
        <span class="badge">PIPELINE <b>{run_note}</b></span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# 6. KPI cards
# --------------------------------------------------------------------------
worst = snapshot.iloc[0]                      # get_latest_snapshot sorts AQI DESC
cleanest = snapshot.iloc[-1]
mean_pm25 = float(kpis["avg_pm2_5"].mean())
above_threshold = int((snapshot["us_aqi"] > config.ALERT_AQI_THRESHOLD).sum())

card_a, card_b, card_c, card_d = st.columns(4)
kpi_card(
    card_a,
    "Worst city right now",
    f"{float(worst['us_aqi']):.0f}",
    "AQI",
    f"{worst['city']} - {config.aqi_band(worst['us_aqi'])}",
    config.aqi_colour(worst["us_aqi"]),
)
kpi_card(
    card_b,
    "Cleanest city right now",
    f"{float(cleanest['us_aqi']):.0f}",
    "AQI",
    f"{cleanest['city']} - {config.aqi_band(cleanest['us_aqi'])}",
    config.aqi_colour(cleanest["us_aqi"]),
)
kpi_card(
    card_c,
    "7-day average PM2.5",
    f"{mean_pm25:.1f}",
    "ug/m3",
    f"WHO 24h guideline is {config.PM25_WHO_LIMIT:.0f} ug/m3",
    "#3fa9f5",
)
kpi_card(
    card_d,
    "Cities over AQI 200",
    f"{above_threshold}",
    f"of {len(snapshot)}",
    f"Alert threshold: {config.ALERT_AQI_THRESHOLD}",
    "#ff6600" if above_threshold else "#00b050",
)

# --------------------------------------------------------------------------
# 7. 3D extruded column map (PyDeck / WebGL)
# --------------------------------------------------------------------------
panel(
    "3D city map - AQI as altitude",
    "Column height and colour are the newest AQI per city. Drag to rotate the camera.",
)

map_frame = snapshot.copy()
map_frame["aqi_value"] = map_frame["us_aqi"].fillna(0).clip(lower=0, upper=500)
map_frame["elevation"] = map_frame["aqi_value"] * 110          # metres; visual only
map_frame["colour"] = [hex_to_rgb(config.aqi_colour(value)) for value in map_frame["us_aqi"]]
map_frame["position"] = [
    [float(lon), float(lat)]
    for lon, lat in zip(map_frame["longitude"], map_frame["latitude"])
]

deck = pdk.Deck(
    layers=[
        pdk.Layer(
            "ColumnLayer",
            data=map_frame,
            get_position="position",
            get_elevation="elevation",
            elevation_scale=4.5,
            radius=52000,
            get_fill_color="colour",
            extruded=True,
            pickable=True,
            auto_highlight=True,
        )
    ],
    initial_view_state=pdk.ViewState(
        latitude=float(map_frame["latitude"].mean()),
        longitude=float(map_frame["longitude"].mean()),
        zoom=4.5,
        pitch=60,
        bearing=-20,
    ),
    map_style=CARTO_DARK,
    tooltip={
        "html": "<b>{city}</b><br/>AQI {aqi_value} ({us_aqi})<br/>PM2.5 {pm2_5} ug/m3",
        "style": {"backgroundColor": "#0e1a2b", "color": "#e8f2ff"},
    },
)
st.pydeck_chart(deck, width="stretch", height=520)

# --------------------------------------------------------------------------
# 8. Plotly 3D weather cloud + city table
# --------------------------------------------------------------------------
panel(
    "Wind x humidity x PM2.5",
    f"Every stored hour from the last {window_hours}h, one dot per city per hour. "
    "Drag to rotate: calm, humid hours sit high on the PM2.5 axis.",
)

left, right = st.columns([1.45, 1])

with left:
    figure = go.Figure()
    for city, group in cloud.groupby("city"):
        figure.add_trace(
            go.Scatter3d(
                x=group["wind_speed_10m"],
                y=group["relative_humidity_2m"],
                z=group["pm2_5"],
                mode="markers",
                name=city,
                marker={
                    "size": 3.4,
                    "opacity": 0.6,
                    "color": group["us_aqi"],
                    "colorscale": "Turbo",
                    "cmin": 0,
                    "cmax": 300,
                    "colorbar": {"title": "AQI", "thickness": 10, "len": 0.6},
                },
                hovertemplate=(
                    f"<b>{city}</b><br>wind %{{x:.1f}} km/h"
                    "<br>humidity %{y:.0f}%<br>PM2.5 %{z:.1f} ug/m3<extra></extra>"
                ),
            )
        )

    figure.update_layout(
        height=560,
        margin={"l": 0, "r": 0, "t": 8, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "y": 1.04, "x": 0, "font": {"size": 11}},
        scene={
            "xaxis": {"title": "Wind (km/h)", "backgroundcolor": "rgba(0,0,0,0)"},
            "yaxis": {"title": "Humidity (%)", "backgroundcolor": "rgba(0,0,0,0)"},
            "zaxis": {"title": "PM2.5 (ug/m3)", "backgroundcolor": "rgba(0,0,0,0)"},
            "camera": {"eye": {"x": 1.6, "y": 1.5, "z": 0.9}},
        },
    )
    st.plotly_chart(figure, width="stretch")

with right:
    panel("City ranking", "Averages over every stored hour, worst first.")
    ranking = kpis.copy()
    ranking["band"] = ranking["avg_aqi"].apply(config.aqi_band)
    st.dataframe(
        ranking[
            ["city", "avg_aqi", "avg_pm2_5", "max_pm2_5", "pct_hours_above_threshold", "band"]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "city": "City",
            "avg_aqi": st.column_config.NumberColumn("Avg AQI", format="%.0f"),
            "avg_pm2_5": st.column_config.NumberColumn("Avg PM2.5", format="%.1f"),
            "max_pm2_5": st.column_config.NumberColumn("Peak PM2.5", format="%.1f"),
            "pct_hours_above_threshold": st.column_config.ProgressColumn(
                f"% hrs > AQI {config.ALERT_AQI_THRESHOLD}",
                min_value=0,
                max_value=100,
                format="%.1f%%",
            ),
            "band": "CPCB band",
        },
    )

# --------------------------------------------------------------------------
# 9. 24-hour recursive forecast
# --------------------------------------------------------------------------
metrics = load_metrics()
city_choice = st.selectbox(
    "Forecast city", list(snapshot["city"]), index=0, key="forecast_city"
)

panel(
    f"{city_choice}: next {horizon} hours",
    "Solid line = measured PM2.5. Dashed line = the model run recursively, one hour at a time.",
)

try:
    forecast_frame = load_forecast(city_choice, horizon)
except Exception as exc:  # noqa: BLE001 - show the reason, never a blank chart
    st.warning(
        f"Could not forecast {city_choice}: {exc}\n\n"
        "Train the models with `python -m src.train` and refresh."
    )
else:
    actual = rolling[city_choice].copy()
    actual["display_time"] = to_ist(actual["observed_at"])
    actual = actual.tail(48)

    forecast_plot = forecast_frame.copy()
    forecast_plot["display_time"] = to_ist(forecast_plot["forecast_time"])

    chart = go.Figure()
    chart.add_trace(
        go.Scatter(
            x=actual["display_time"],
            y=actual["pm2_5"],
            mode="lines",
            name="Measured",
            line={"color": "#3fa9f5", "width": 2.4},
        )
    )
    chart.add_trace(
        go.Scatter(
            x=forecast_plot["display_time"],
            y=forecast_plot["predicted_pm2_5"],
            mode="lines+markers",
            name="Forecast",
            line={"color": "#ff9f1c", "width": 2.4, "dash": "dash"},
            marker={"size": 5},
        )
    )
    chart.add_hline(
        y=config.PM25_WHO_LIMIT,
        line={"color": "#00b050", "width": 1, "dash": "dot"},
        annotation_text=f"WHO 24h limit {config.PM25_WHO_LIMIT:.0f}",
        annotation_position="top left",
    )
    chart.update_layout(
        height=380,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.03)",
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.1, "x": 0},
        xaxis={"title": "Time (IST)"},
        yaxis={"title": "PM2.5 (ug/m3)", "rangemode": "tozero"},
    )
    st.plotly_chart(chart, width="stretch")

    city_metrics = metrics.get("cities", {}).get(city_choice, {})
    if city_metrics:
        measured = city_metrics["metrics"]
        baseline = city_metrics["baseline_metrics"]
        st.caption(
            f"Measured on the untouched last 20% of the timeline: "
            f"{city_metrics['model_name'].replace('_', ' ')} MAE "
            f"{measured['mae']:.2f} ug/m3 (RMSE {measured['rmse']:.2f}) vs "
            f"persistence MAE {baseline['mae']:.2f}. "
            f"Beyond a few hours the error compounds and weather is held constant, "
            f"so treat the far end as a trend, not a promise."
        )
    else:
        st.caption("No Phase 3 metrics found for this city - run `python -m src.train`.")

# --------------------------------------------------------------------------
# 10. Alert simulator (offline; nothing is ever sent from the dashboard)
# --------------------------------------------------------------------------
panel(
    "Alert simulator",
    "Rehearse exactly what the alert email would say. This panel never sends a message.",
)

with st.expander("Open the simulator", expanded=False):
    threshold = st.slider(
        "Alert threshold (AQI)", 50, 400, int(config.ALERT_AQI_THRESHOLD), 10,
        help="Phase 4 uses 200 ('Poor'). Raise it to see what a calmer policy looks like.",
    )
    mode = st.radio(
        "Mode",
        ["Read the database (dry run)", "Simulate a value"],
        horizontal=True,
    )

    if mode == "Read the database (dry run)":
        if st.button("Check the live database"):
            text, suppressed = check_alerts_now(float(threshold))
            if text:
                st.code(text, language="text")
            else:
                st.info("No city is above this threshold right now - the bot stays quiet.")
            if suppressed:
                st.caption(
                    "Suppressed by the 6-hour cooldown: "
                    + ", ".join(f"{item['city']} ({item['reason']})" for item in suppressed)
                )
    else:
        sim_col_a, sim_col_b, sim_col_c = st.columns(3)
        sim_city = sim_col_a.selectbox("City", list(config.CITIES), key="sim_city")
        sim_aqi = sim_col_b.number_input("Simulated AQI", 0, 500, 285, 5)
        # A real alert email always carries the PM2.5 measured with the AQI.
        # A bare AQI has no PM2.5, and hard-coding None printed "n/a" in every
        # rehearsal - which looks broken. Ask for the PM2.5 too, defaulted to
        # that city's newest measured value so one click already looks real.
        measured_pm25 = snapshot.loc[snapshot["city"] == sim_city, "pm2_5"]
        default_pm25 = float(measured_pm25.iloc[0]) if len(measured_pm25) else 0.0
        default_pm25 = min(max(default_pm25, 0.0), 1000.0)
        sim_pm25 = sim_col_c.number_input(
            "Simulated PM2.5 (ug/m3)", 0.0, 1000.0, round(default_pm25, 1), 1.0
        )
        if st.button("Build the simulated alert"):
            candidate = alerts.candidate_from_reading(
                sim_city, db.utc_now_iso(), float(sim_aqi), float(sim_pm25)
            )
            st.code(
                alerts.build_alert_text(
                    [candidate], threshold=float(threshold), total_cities=len(config.CITIES)
                ),
                language="text",
            )

    st.caption(
        "The AQI and PM2.5 above are the values you supplied - a rehearsal, not "
        "a measurement. Sending for real happens only in the GitHub Action, "
        "using repository secrets over SMTP; no password exists in this app."
    )

# --------------------------------------------------------------------------
# 11. Export + measured accuracy
# --------------------------------------------------------------------------
panel("Take the data with you", "The snapshot is a plain CSV, ready for Excel or a report.")

export = snapshot.merge(kpis, on="city", how="left")
export["cpcb_band"] = export["us_aqi"].apply(config.aqi_band)
export["observed_at_ist"] = to_ist(export["observed_at"]).dt.strftime("%Y-%m-%d %H:%M")

download_col, accuracy_col = st.columns([1, 1.6])

with download_col:
    st.download_button(
        "Download the latest snapshot (CSV)",
        export.to_csv(index=False).encode("utf-8"),
        file_name="urbanpulse_latest_snapshot.csv",
        mime="text/csv",
        width="stretch",
    )
    st.caption(f"{len(export)} rows, {len(export.columns)} columns.")

with accuracy_col:
    if metrics.get("ranking"):
        with st.expander("Measured model accuracy (Phase 3, untouched test window)"):
            table = pd.DataFrame(metrics["ranking"])
            st.dataframe(
                table[
                    ["city", "model_name", "mae", "rmse", "baseline_mae", "improvement_pct"]
                ],
                width="stretch",
                hide_index=True,
                column_config={
                    "city": "City",
                    "model_name": "Best model",
                    "mae": st.column_config.NumberColumn("MAE", format="%.2f"),
                    "rmse": st.column_config.NumberColumn("RMSE", format="%.2f"),
                    "baseline_mae": st.column_config.NumberColumn("Persistence MAE", format="%.2f"),
                    "improvement_pct": st.column_config.NumberColumn("Better %", format="%.1f"),
                },
            )
            st.caption(
                f"Generated {metrics.get('generated_at', 'unknown')}. No number on this "
                "page is typed by hand."
            )
    else:
        st.info("Run `python -m src.train` to generate models/metrics.json.")

st.markdown('<div class="section-rule"></div>', unsafe_allow_html=True)
st.caption(
    "UrbanPulse | data: Open-Meteo | storage: SQLite | "
    "models: scikit-learn | UI: Streamlit + PyDeck + Plotly | 100% Python, Rs 0 budget"
)

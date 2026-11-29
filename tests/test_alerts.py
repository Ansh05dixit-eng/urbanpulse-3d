"""Phase 4 tests - threshold logic, cooldown, formatting, delivery and workflow.

The alert path is the part of a project that can embarrass you in public:
spamming a group chat, or staying silent when the air is dangerous. So it gets
the same treatment as the model - every branch tested offline with a fake
Telegram session and no network.

Run:
    python -m pytest tests/test_alerts.py -v
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from src import alerts, config, db

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = PROJECT_ROOT / ".github" / "workflows" / "pipeline.yml"


# --------------------------------------------------------------------------
# Test doubles
# --------------------------------------------------------------------------
class FakeResponse:
    def __init__(self, payload, status_code=200, text=""):
        self._payload = payload
        self.status_code = status_code
        self.text = text or str(payload)

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    """Records the request instead of calling Telegram."""

    def __init__(self, response=None):
        self.response = response or FakeResponse({"ok": True, "result": {"message_id": 42, "date": 1}})
        self.calls: list[dict] = []

    def post(self, url, json=None, timeout=None):
        self.calls.append({"url": url, "json": json, "timeout": timeout})
        return self.response


def ok_response(message_id=42):
    return FakeResponse({"ok": True, "result": {"message_id": message_id, "date": 1700000000}})


# --------------------------------------------------------------------------
# Database fixtures
# --------------------------------------------------------------------------
def seed(tmp_path, rows, city="Delhi"):
    """Create a database with one city and the given (time, aqi) rows."""
    connection = db.connect(tmp_path / "alerts.db")
    db.init_db(connection)

    records = []
    for index, (stamp, aqi) in enumerate(rows):
        records.append(
            {
                "city": city,
                "time": stamp,
                "pm2_5": float(aqi) / 2.0,
                "us_aqi": float(aqi),
                "pm10": 0.0,
                "carbon_monoxide": 0.0,
                "nitrogen_dioxide": 0.0,
                "sulphur_dioxide": 0.0,
                "ozone": 0.0,
                "temperature_2m": 20.0,
                "relative_humidity_2m": 60.0,
                "wind_speed_10m": 3.0,
                "precipitation": 0.0,
                "surface_pressure": 1000.0,
            }
        )
    csv_path = tmp_path / f"seed_{city}_{len(rows)}.csv"
    pd.DataFrame(records).to_csv(csv_path, index=False)
    db.load_csv(connection, csv_path)
    return connection


@pytest.fixture()
def polluted(tmp_path):
    """Delhi latest hour is AQI 250, Mumbai latest hour is AQI 120."""
    connection = seed(tmp_path, [("2026-11-30T22:00:00Z", 90), ("2026-11-30T23:00:00Z", 250)], city="Delhi")
    mumbai = pd.DataFrame(
        [
            {
                "city": "Mumbai",
                "time": "2026-11-30T23:00:00Z",
                "pm2_5": 60.0,
                "us_aqi": 120.0,
                "pm10": 0.0,
                "carbon_monoxide": 0.0,
                "nitrogen_dioxide": 0.0,
                "sulphur_dioxide": 0.0,
                "ozone": 0.0,
                "temperature_2m": 24.0,
                "relative_humidity_2m": 80.0,
                "wind_speed_10m": 2.0,
                "precipitation": 0.0,
                "surface_pressure": 1005.0,
            }
        ]
    )
    path = tmp_path / "mumbai.csv"
    mumbai.to_csv(path, index=False)
    db.load_csv(connection, path)
    yield connection
    connection.close()


# --------------------------------------------------------------------------
# 1. Threshold selection
# --------------------------------------------------------------------------
def test_only_cities_above_the_threshold_become_candidates(polluted):
    candidates = alerts.candidates_from_db(polluted, threshold=200)

    assert [candidate.city for candidate in candidates] == ["Delhi"]
    assert candidates[0].aqi == pytest.approx(250.0)


def test_candidate_uses_the_latest_reading_not_the_average(polluted):
    candidate = alerts.candidates_from_db(polluted, threshold=200)[0]
    assert candidate.observed_at == "2026-11-30T23:00:00Z"


def test_candidate_carries_the_cpcb_band(polluted):
    candidate = alerts.candidates_from_db(polluted, threshold=200)[0]

    assert candidate.band == config.aqi_band(250) == "Poor"


def test_no_candidates_when_threshold_is_high(polluted):
    assert alerts.candidates_from_db(polluted, threshold=400) == []


def test_band_boundaries_follow_the_cpcb_table():
    assert alerts.candidate_from_reading("X", "t", 100, 10).band == "Satisfactory"
    assert alerts.candidate_from_reading("X", "t", 201, 10).band == "Poor"
    assert alerts.candidate_from_reading("X", "t", 450, 10).band == "Severe"


# --------------------------------------------------------------------------
# 2. Message formatting
# --------------------------------------------------------------------------
def test_message_contains_city_aqi_band_and_pm25():
    candidate = alerts.candidate_from_reading("Delhi", "2026-11-30T23:00:00Z", 250, 156.5)
    text = alerts.build_alert_text([candidate], threshold=200, total_cities=6)

    assert "URBANPULSE AIR QUALITY ALERT" in text
    assert "Delhi" in text
    assert "AQI 250" in text
    assert "Poor" in text
    assert "156.5" in text
    assert "ug/m3" in text
    assert "2026-11-30T23:00:00Z" in text
    assert "1 of 6 tracked cities" in text


def test_message_is_pure_ascii():
    """Windows consoles are cp1252; a stray micro sign crashes the CLI."""
    candidate = alerts.candidate_from_reading("Delhi", "2026-11-30T23:00:00Z", 250, 156.5)
    assert alerts.build_alert_text([candidate]).isascii()


def test_message_handles_missing_pm25():
    candidate = alerts.candidate_from_reading("Delhi", "2026-11-30T23:00:00Z", 250, None)
    assert "n/a" in alerts.build_alert_text([candidate])


def test_message_lists_every_city():
    text = alerts.build_alert_text(
        [
            alerts.candidate_from_reading("Delhi", "t1", 250, 156.5),
            alerts.candidate_from_reading("Mumbai", "t2", 210, 100.0),
        ],
        total_cities=6,
    )
    assert "Delhi" in text and "Mumbai" in text
    assert "2 of 6 tracked cities" in text


def test_empty_message_for_no_candidates():
    assert alerts.build_alert_text([]) == ""


# --------------------------------------------------------------------------
# 3. Cooldown
# --------------------------------------------------------------------------
def test_first_run_has_nothing_suppressed(polluted):
    to_send, suppressed = alerts.select_alerts(polluted, threshold=200, cooldown_hours=6)

    assert [candidate.city for candidate in to_send] == ["Delhi"]
    assert suppressed == []


def test_sent_alert_suppresses_the_next_run(polluted):
    to_send, _ = alerts.select_alerts(polluted, threshold=200)
    db.record_alert(
        polluted,
        city=to_send[0].city,
        observed_at=to_send[0].observed_at,
        aqi=to_send[0].aqi,
        pm2_5=to_send[0].pm2_5,
        status="sent",
    )

    to_send_again, suppressed = alerts.select_alerts(polluted, threshold=200, cooldown_hours=6)

    assert to_send_again == []
    assert suppressed[0]["city"] == "Delhi"
    assert "cooldown" in suppressed[0]["reason"]


def test_alert_allowed_again_after_the_cooldown(polluted):
    db.record_alert(
        polluted,
        city="Delhi",
        observed_at="2026-11-30T17:00:00Z",
        aqi=210,
        pm2_5=100.0,
        status="sent",
        sent_at="2026-11-30T17:00:00Z",
    )
    now = datetime(2026, 11, 30, 23, 30, tzinfo=timezone.utc)

    to_send, suppressed = alerts.select_alerts(
        polluted, threshold=200, cooldown_hours=6, now=now
    )

    assert [candidate.city for candidate in to_send] == ["Delhi"], "6.5h later it may alert again"
    assert suppressed == []


def test_failed_delivery_does_not_create_a_cooldown(polluted):
    db.record_alert(
        polluted, city="Delhi", observed_at="2026-11-30T23:00:00Z",
        aqi=250, pm2_5=156.5, status="failed", note="network down",
    )

    to_send, _ = alerts.select_alerts(polluted, threshold=200, cooldown_hours=6)

    assert [candidate.city for candidate in to_send] == ["Delhi"], "a failure must not silence the next run"


def test_negative_cooldown_is_rejected(polluted):
    with pytest.raises(alerts.AlertError, match="cooldown"):
        alerts.select_alerts(polluted, cooldown_hours=-1)


# --------------------------------------------------------------------------
# 4. Telegram delivery
# --------------------------------------------------------------------------
def test_send_posts_the_right_url_and_payload():
    session = FakeSession(ok_response(message_id=99))

    result = alerts.send_telegram("hello", token="abc", chat_id="123", session=session)

    assert result["message_id"] == 99
    call = session.calls[0]
    assert call["url"] == "https://api.telegram.org/botabc/sendMessage"
    assert call["json"]["chat_id"] == "123"
    assert call["json"]["text"] == "hello"
    assert call["json"]["disable_web_page_preview"] is True


def test_send_raises_when_telegram_returns_ok_false():
    session = FakeSession(FakeResponse({"ok": False, "description": "chat not found"}))

    with pytest.raises(alerts.TelegramError, match="chat not found"):
        alerts.send_telegram("hello", token="abc", chat_id="123", session=session)


def test_send_raises_on_http_error():
    session = FakeSession(FakeResponse({"ok": False}, status_code=502, text="bad gateway"))

    with pytest.raises(alerts.TelegramError, match="HTTP 502"):
        alerts.send_telegram("hello", token="abc", chat_id="123", session=session)


def test_send_raises_on_non_json_body():
    session = FakeSession(FakeResponse(ValueError("not json")))

    with pytest.raises(alerts.TelegramError, match="non-JSON"):
        alerts.send_telegram("hello", token="abc", chat_id="123", session=session)


def test_send_requires_credentials():
    with pytest.raises(alerts.AlertError, match="required"):
        alerts.send_telegram("hello", token="", chat_id="123", session=FakeSession())


def test_send_refuses_an_empty_message():
    with pytest.raises(alerts.AlertError, match="empty"):
        alerts.send_telegram("   ", token="abc", chat_id="123", session=FakeSession())


def test_send_wraps_network_errors():
    class BrokenSession:
        def post(self, *args, **kwargs):
            raise alerts.requests.Timeout("too slow")

    with pytest.raises(alerts.TelegramError, match="network error"):
        alerts.send_telegram("hello", token="abc", chat_id="123", session=BrokenSession())


# --------------------------------------------------------------------------
# 5. run(): the whole path
# --------------------------------------------------------------------------
def test_run_dry_run_sends_nothing_and_writes_nothing(polluted):
    session = FakeSession()
    summary = alerts.run(polluted, threshold=200, dry_run=True, token="t", chat_id="1", session=session)

    assert summary["status"] == "dry_run"
    assert summary["sent"] == 0
    assert summary["text"] and "Delhi" in summary["text"]
    assert session.calls == [], "dry run must never call Telegram"
    assert polluted.execute("SELECT COUNT(*) FROM alerts_sent").fetchone()[0] == 0


def test_run_sends_and_logs_the_alert(polluted):
    session = FakeSession(ok_response(message_id=555))
    summary = alerts.run(polluted, threshold=200, token="t", chat_id="1", session=session)

    assert summary["status"] == "ok"
    assert summary["sent"] == 1
    row = polluted.execute("SELECT city, aqi, status, message_id FROM alerts_sent").fetchone()
    assert row["city"] == "Delhi"
    assert row["aqi"] == pytest.approx(250.0)
    assert row["status"] == "sent"
    assert row["message_id"] == "555"


def test_run_skips_cleanly_without_credentials(polluted):
    summary = alerts.run(polluted, threshold=200, token=None, chat_id=None)

    assert summary["status"] == "skipped_no_credentials"
    assert summary["text"], "the message is still built so the log explains itself"
    assert polluted.execute("SELECT COUNT(*) FROM alerts_sent").fetchone()[0] == 0


def test_run_records_a_failed_delivery(polluted):
    session = FakeSession(FakeResponse({"ok": False, "description": "blocked"}))
    summary = alerts.run(polluted, threshold=200, token="t", chat_id="1", session=session)

    assert summary["status"] == "failed"
    assert "blocked" in summary["error"]
    statuses = [row["status"] for row in polluted.execute("SELECT status FROM alerts_sent")]
    assert statuses == ["failed"]


def test_run_reports_no_alerts_when_air_is_clean(tmp_path):
    connection = seed(tmp_path, [("2026-11-30T23:00:00Z", 80)])
    try:
        summary = alerts.run(connection, threshold=200, token="t", chat_id="1", session=FakeSession())
    finally:
        connection.close()

    assert summary["status"] == "no_alerts"
    assert summary["text"] is None


# --------------------------------------------------------------------------
# 6. CLI: dry-run, simulator, exit codes
# --------------------------------------------------------------------------
def test_cli_dry_run_prints_and_exits_zero(polluted, tmp_path, capsys):
    code = alerts.main(["--db", str(tmp_path / "alerts.db"), "--dry-run"])

    output = capsys.readouterr().out
    assert code == 0
    assert "DRY RUN" in output
    assert "Delhi" in output


def test_cli_simulator_needs_no_database(tmp_path, capsys):
    code = alerts.main(["--db", str(tmp_path / "does_not_exist.db"), "--simulate-aqi", "285"])

    output = capsys.readouterr().out
    assert code == 0
    assert "AQI 285" in output
    assert "Poor" in output
    assert "database untouched" in output
    assert not (tmp_path / "does_not_exist.db").exists(), "the simulator must not create files"


def test_cli_simulator_can_use_another_city(capsys):
    code = alerts.main(["--simulate-aqi", "420", "--simulate-city", "Mumbai"])

    output = capsys.readouterr().out
    assert code == 0
    assert "Mumbai" in output
    assert "Severe" in output


def test_cli_returns_zero_when_threshold_is_not_crossed(tmp_path, capsys):
    connection = seed(tmp_path, [("2026-11-30T23:00:00Z", 50)])
    connection.close()

    code = alerts.main(["--db", str(tmp_path / "alerts.db"), "--dry-run"])

    assert code == 0
    assert "No cities above" in capsys.readouterr().out


def test_cli_requires_credentials_only_when_asked(polluted, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv(alerts.TOKEN_ENV, raising=False)
    monkeypatch.delenv(alerts.CHAT_ENV, raising=False)
    monkeypatch.setattr(alerts, "load_dotenv", lambda: None)   # ignore any local .env

    relaxed = alerts.main(["--db", str(tmp_path / "alerts.db"), "--dry-run"])
    strict = alerts.main(
        ["--db", str(tmp_path / "alerts.db"), "--dry-run", "--require-credentials"]
    )

    capsys.readouterr()
    assert relaxed == 0
    assert strict == 0, "--dry-run never sends, so credentials are irrelevant"


def test_cli_strict_mode_exits_two_without_credentials(polluted, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv(alerts.TOKEN_ENV, raising=False)
    monkeypatch.delenv(alerts.CHAT_ENV, raising=False)
    monkeypatch.setattr(alerts, "load_dotenv", lambda: None)

    code = alerts.main(["--db", str(tmp_path / "alerts.db"), "--require-credentials"])

    assert code == 2
    assert "not configured" in capsys.readouterr().out


# --------------------------------------------------------------------------
# 7. Database helpers
# --------------------------------------------------------------------------
def test_alert_table_exists_after_init(tmp_path):
    connection = db.connect(tmp_path / "empty.db")
    db.init_db(connection)
    try:
        tables = {
            row["name"]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert "alerts_sent" in tables
        assert db.get_last_alert(connection, "Delhi") is None
    finally:
        connection.close()


def test_record_alert_returns_an_id(polluted):
    alert_id = db.record_alert(
        polluted, city="Delhi", observed_at="2026-11-30T23:00:00Z",
        aqi=250, pm2_5=156.5, status="sent",
    )
    assert alert_id >= 1


# --------------------------------------------------------------------------
# 8. The workflow itself (a typo here silently stops all automation)
# --------------------------------------------------------------------------
def test_workflow_exists():
    assert WORKFLOW.is_file(), "the GitHub Action is the whole point of Phase 4"


def test_workflow_runs_every_six_hours():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert 'cron: "0 */6 * * *"' in text
    assert "workflow_dispatch" in text


def test_workflow_runs_every_pipeline_stage():
    text = WORKFLOW.read_text(encoding="utf-8")
    for command in (
        "python -m src.ingest",
        "python -m src.db",
        "python -m src.train",
        "python -m src.alerts",
    ):
        assert command in text, f"workflow is missing: {command}"


def test_workflow_reads_telegram_secrets():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "secrets.TELEGRAM_BOT_TOKEN" in text
    assert "secrets.TELEGRAM_CHAT_ID" in text
    assert "--simulate-aqi" in text, "unconfigured forks must rehearse instead of failing"


def test_env_example_has_both_keys():
    text = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "TELEGRAM_BOT_TOKEN=" in text
    assert "TELEGRAM_CHAT_ID=" in text

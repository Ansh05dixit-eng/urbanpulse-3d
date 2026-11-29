"""Phase 4 tests - threshold logic, cooldown, formatting, delivery and workflow.

The alert path is the part of a project that can embarrass you in public:
spamming an inbox, or staying silent when the air is dangerous. So it gets the
same treatment as the model - every branch tested offline with a fake SMTP
client and no network.

Run:
    python -m pytest tests/test_alerts.py -v
"""

from __future__ import annotations

import smtplib
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from src import alerts, config, db

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = PROJECT_ROOT / ".github" / "workflows" / "pipeline.yml"

SETTINGS = alerts.EmailSettings(
    sender="urbanpulse@example.com",
    recipient="owner@example.com",
    password="app-password",
)


# --------------------------------------------------------------------------
# Test doubles
# --------------------------------------------------------------------------
class FakeSMTP:
    """Stands in for smtplib.SMTP_SSL: records instead of sending."""

    def __init__(self, fail_at: str | None = None, error: Exception | None = None):
        self.fail_at = fail_at
        self.error = error
        self.login_args: tuple[str, str] | None = None
        self.messages: list = []
        self.quit_called = False

    def login(self, user, password):
        if self.fail_at == "login":
            raise self.error
        self.login_args = (user, password)

    def send_message(self, message):
        if self.fail_at == "send":
            raise self.error
        self.messages.append(message)

    def quit(self):
        self.quit_called = True


def factory_for(client: FakeSMTP):
    """An smtp_factory that always returns the same fake client."""
    return lambda settings, timeout: client


def broken_factory(settings, timeout):
    raise OSError("connection refused")


# --------------------------------------------------------------------------
# Database fixtures
# --------------------------------------------------------------------------
def seed(tmp_path, rows, city="Delhi"):
    """Create a database with one city and the given (time, aqi) rows."""
    connection = db.connect(tmp_path / "alerts.db")
    db.init_db(connection)

    records = []
    for stamp, aqi in rows:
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
    connection = seed(tmp_path, [("2026-11-20T22:00:00Z", 90), ("2026-11-20T23:00:00Z", 250)])
    mumbai = pd.DataFrame(
        [
            {
                "city": "Mumbai",
                "time": "2026-11-20T23:00:00Z",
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
    assert candidate.observed_at == "2026-11-20T23:00:00Z"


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
# 2. Message formatting (plain text + HTML)
# --------------------------------------------------------------------------
def test_message_contains_city_aqi_band_and_pm25():
    candidate = alerts.candidate_from_reading("Delhi", "2026-11-20T23:00:00Z", 250, 156.5)
    text = alerts.build_alert_text([candidate], threshold=200, total_cities=6)

    assert "URBANPULSE AIR QUALITY ALERT" in text
    assert "Delhi" in text
    assert "AQI 250" in text
    assert "Poor" in text
    assert "156.5" in text
    assert "ug/m3" in text
    assert "2026-11-20T23:00:00Z" in text
    assert "1 of 6 tracked cities" in text


def test_message_is_pure_ascii():
    """Windows consoles are cp1252; a stray micro sign crashes the CLI."""
    candidate = alerts.candidate_from_reading("Delhi", "2026-11-20T23:00:00Z", 250, 156.5)
    assert alerts.build_alert_text([candidate]).isascii()


def test_message_is_ascii_even_with_the_email_subject():
    candidate = alerts.candidate_from_reading("Bengaluru", "2026-11-20T23:00:00Z", 310, 210.0)
    assert alerts.build_subject([candidate]).isascii()


def test_message_handles_missing_pm25():
    candidate = alerts.candidate_from_reading("Delhi", "2026-11-20T23:00:00Z", 250, None)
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
    assert alerts.build_alert_html([]) == ""
    assert alerts.build_subject([]) == ""


def test_subject_names_the_worst_city_for_a_single_alert():
    candidate = alerts.candidate_from_reading("Delhi", "t", 228, 156.5)
    assert alerts.build_subject([candidate]) == "[UrbanPulse] Delhi AQI 228 (Poor)"


def test_subject_counts_the_cities_for_multiple_alerts():
    candidates = [
        alerts.candidate_from_reading("Delhi", "t1", 250, 156.5),
        alerts.candidate_from_reading("Mumbai", "t2", 210, 100.0),
    ]
    subject = alerts.build_subject(candidates, threshold=200)

    assert "2 cities above AQI 200" in subject
    assert "Delhi worst at 250" in subject


def test_html_body_is_a_styled_table_with_the_band_colour():
    candidate = alerts.candidate_from_reading("Delhi", "2026-11-20T23:00:00Z", 250, 156.5)
    body = alerts.build_alert_html([candidate], threshold=200, total_cities=6)

    assert "<table" in body
    assert "Delhi" in body
    assert "156.5 ug/m3" in body
    assert config.aqi_colour(250) in body, "the AQI pill must use the CPCB colour"
    assert "1 of 6 tracked cities" in body


def test_html_body_escapes_anything_from_the_database():
    candidate = alerts.candidate_from_reading("<b>Delhi</b>", "t", 250, 10.0)
    body = alerts.build_alert_html([candidate])

    assert "<b>Delhi</b>" not in body
    assert "&lt;b&gt;Delhi&lt;/b&gt;" in body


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
        observed_at="2026-11-20T17:00:00Z",
        aqi=210,
        pm2_5=100.0,
        status="sent",
        sent_at="2026-11-20T17:00:00Z",
    )
    now = datetime(2026, 11, 20, 23, 30, tzinfo=timezone.utc)

    to_send, suppressed = alerts.select_alerts(
        polluted, threshold=200, cooldown_hours=6, now=now
    )

    assert [candidate.city for candidate in to_send] == ["Delhi"], "6.5h later it may alert again"
    assert suppressed == []


def test_failed_delivery_does_not_create_a_cooldown(polluted):
    db.record_alert(
        polluted, city="Delhi", observed_at="2026-11-20T23:00:00Z",
        aqi=250, pm2_5=156.5, status="failed", note="network down",
    )

    to_send, _ = alerts.select_alerts(polluted, threshold=200, cooldown_hours=6)

    assert [candidate.city for candidate in to_send] == ["Delhi"], "a failure must not silence the next run"


def test_negative_cooldown_is_rejected(polluted):
    with pytest.raises(alerts.AlertError, match="cooldown"):
        alerts.select_alerts(polluted, cooldown_hours=-1)


# --------------------------------------------------------------------------
# 4. Settings read from the environment
# --------------------------------------------------------------------------
def test_settings_defaults_to_gmail_ssl():
    settings = alerts.EmailSettings.from_env({})

    assert settings.host == "smtp.gmail.com"
    assert settings.port == 465
    assert settings.use_ssl is True
    assert settings.is_configured is False, "empty secrets must not look configured"


def test_settings_read_every_variable():
    settings = alerts.EmailSettings.from_env(
        {
            "ALERT_EMAIL_FROM": " me@gmail.com ",
            "ALERT_EMAIL_TO": "owner@gmail.com",
            "ALERT_EMAIL_PASSWORD": "abcdabcdabcdabcd",
            "ALERT_SMTP_HOST": "smtp.zoho.in",
            "ALERT_SMTP_PORT": "465",
        }
    )

    assert settings.sender == "me@gmail.com", "surrounding spaces are trimmed"
    assert settings.is_configured is True
    assert settings.host == "smtp.zoho.in"


def test_port_587_switches_to_starttls():
    settings = alerts.EmailSettings.from_env({"ALERT_SMTP_PORT": "587"})
    assert settings.use_ssl is False


def test_a_non_numeric_port_is_rejected_clearly():
    with pytest.raises(alerts.EmailError, match="must be a number"):
        alerts.EmailSettings.from_env({"ALERT_SMTP_PORT": "forty"})


def test_an_impossible_port_is_rejected():
    with pytest.raises(alerts.EmailError, match="between 1 and 65535"):
        alerts.EmailSettings.from_env({"ALERT_SMTP_PORT": "70000"})


# --------------------------------------------------------------------------
# 5. Delivery over SMTP
# --------------------------------------------------------------------------
def test_send_builds_the_message_and_logs_in():
    client = FakeSMTP()

    result = alerts.send_email(
        "hello", settings=SETTINGS, subject="[UrbanPulse] test", smtp_factory=factory_for(client)
    )

    assert result["ok"] is True
    assert result["message_id"].startswith("<")
    assert client.login_args == ("urbanpulse@example.com", "app-password")
    message = client.messages[0]
    assert message["Subject"] == "[UrbanPulse] test"
    assert message["From"] == "urbanpulse@example.com"
    assert message["To"] == "owner@example.com"
    assert message["Message-ID"] == result["message_id"]
    assert message["Date"] is not None


def test_send_includes_a_plain_and_an_html_part():
    client = FakeSMTP()

    alerts.send_email(
        "plain body",
        settings=SETTINGS,
        subject="s",
        html_body="<p>html body</p>",
        smtp_factory=factory_for(client),
    )

    message = client.messages[0]
    assert message.get_content_type() == "multipart/alternative"
    assert message.get_body(("plain",)).get_content().strip() == "plain body"
    assert message.get_body(("html",)).get_content().strip() == "<p>html body</p>"
    assert message.get_body(("plain",)).get_content_type() == "text/plain"


def test_send_requires_credentials():
    empty = alerts.EmailSettings(sender="", recipient="", password="")

    with pytest.raises(alerts.AlertError, match="required"):
        alerts.send_email("hello", settings=empty, subject="s", smtp_factory=factory_for(FakeSMTP()))


def test_send_refuses_an_empty_message():
    with pytest.raises(alerts.AlertError, match="empty"):
        alerts.send_email("   ", settings=SETTINGS, subject="s", smtp_factory=factory_for(FakeSMTP()))


def test_send_refuses_a_missing_subject():
    with pytest.raises(alerts.AlertError, match="subject"):
        alerts.send_email("hello", settings=SETTINGS, subject="  ", smtp_factory=factory_for(FakeSMTP()))


def test_send_wraps_a_rejected_login():
    client = FakeSMTP(
        fail_at="login",
        error=smtplib.SMTPAuthenticationError(535, b"Username and Password not accepted"),
    )

    with pytest.raises(alerts.EmailError, match="SMTP delivery failed"):
        alerts.send_email("hello", settings=SETTINGS, subject="s", smtp_factory=factory_for(client))


def test_send_wraps_a_rejected_message():
    client = FakeSMTP(fail_at="send", error=smtplib.SMTPServerDisconnected("gone"))

    with pytest.raises(alerts.EmailError, match="SMTP delivery failed"):
        alerts.send_email("hello", settings=SETTINGS, subject="s", smtp_factory=factory_for(client))


def test_send_wraps_a_connection_failure():
    with pytest.raises(alerts.EmailError, match="connection refused"):
        alerts.send_email("hello", settings=SETTINGS, subject="s", smtp_factory=broken_factory)


def test_the_connection_is_closed_even_when_sending_fails():
    client = FakeSMTP(fail_at="send", error=smtplib.SMTPException("nope"))

    with pytest.raises(alerts.EmailError):
        alerts.send_email("hello", settings=SETTINGS, subject="s", smtp_factory=factory_for(client))

    assert client.quit_called is True, "a leaked socket would eventually exhaust connections"


def test_port_465_connects_over_ssl(monkeypatch):
    opened = {}

    class FakeSSL:
        def __init__(self, host, port, timeout=None):
            opened["args"] = (host, port, timeout)

    monkeypatch.setattr(alerts.smtplib, "SMTP_SSL", FakeSSL)

    alerts._open_smtp(SETTINGS, timeout=10)

    assert opened["args"] == ("smtp.gmail.com", 465, 10)


def test_port_587_upgrades_with_starttls(monkeypatch):
    client = FakeSMTP()
    client.ehlo_calls = 0
    client.starttls_called = False

    def ehlo():
        client.ehlo_calls += 1

    def starttls():
        client.starttls_called = True

    client.ehlo = ehlo
    client.starttls = starttls
    monkeypatch.setattr(alerts.smtplib, "SMTP", lambda host, port, timeout=None: client)

    settings = alerts.EmailSettings("a@b.c", "d@e.f", "pw", port=587)
    alerts._open_smtp(settings, timeout=10)

    assert client.starttls_called is True
    assert client.ehlo_calls == 2, "EHLO before and after the TLS upgrade"


# --------------------------------------------------------------------------
# 6. run(): the whole path
# --------------------------------------------------------------------------
def test_run_dry_run_sends_nothing_and_writes_nothing(polluted):
    client = FakeSMTP()
    summary = alerts.run(
        polluted, threshold=200, dry_run=True, settings=SETTINGS, smtp_factory=factory_for(client)
    )

    assert summary["status"] == "dry_run"
    assert summary["sent"] == 0
    assert summary["text"] and "Delhi" in summary["text"]
    assert client.messages == [], "dry run must never connect to the mail server"
    assert polluted.execute("SELECT COUNT(*) FROM alerts_sent").fetchone()[0] == 0


def test_run_sends_and_logs_the_alert(polluted):
    client = FakeSMTP()
    summary = alerts.run(
        polluted, threshold=200, settings=SETTINGS, smtp_factory=factory_for(client)
    )

    assert summary["status"] == "ok"
    assert summary["sent"] == 1
    row = polluted.execute("SELECT city, aqi, status, message_id FROM alerts_sent").fetchone()
    assert row["city"] == "Delhi"
    assert row["aqi"] == pytest.approx(250.0)
    assert row["status"] == "sent"
    assert row["message_id"].startswith("<"), "the Message-ID is logged for tracing"
    assert client.messages[0]["Subject"] == "[UrbanPulse] Delhi AQI 250 (Poor)"


def test_run_skips_cleanly_without_credentials(polluted):
    summary = alerts.run(polluted, threshold=200, settings=None)

    assert summary["status"] == "skipped_no_credentials"
    assert summary["text"], "the message is still built so the log explains itself"
    assert polluted.execute("SELECT COUNT(*) FROM alerts_sent").fetchone()[0] == 0


def test_run_records_a_failed_delivery(polluted):
    client = FakeSMTP(fail_at="login", error=smtplib.SMTPAuthenticationError(535, b"blocked"))
    summary = alerts.run(
        polluted, threshold=200, settings=SETTINGS, smtp_factory=factory_for(client)
    )

    assert summary["status"] == "failed"
    assert "SMTP delivery failed" in summary["error"]
    statuses = [row["status"] for row in polluted.execute("SELECT status FROM alerts_sent")]
    assert statuses == ["failed"]


def test_run_reports_no_alerts_when_air_is_clean(tmp_path):
    connection = seed(tmp_path, [("2026-11-20T23:00:00Z", 80)])
    try:
        summary = alerts.run(connection, threshold=200, settings=SETTINGS)
    finally:
        connection.close()

    assert summary["status"] == "no_alerts"
    assert summary["text"] is None


# --------------------------------------------------------------------------
# 7. CLI: dry-run, simulator, exit codes
# --------------------------------------------------------------------------
def clean_env(monkeypatch):
    for name in (
        alerts.FROM_ENV,
        alerts.TO_ENV,
        alerts.PASSWORD_ENV,
        alerts.HOST_ENV,
        alerts.PORT_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(alerts, "load_dotenv", lambda: None)   # ignore any local .env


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
    assert "Subject: [UrbanPulse] Delhi AQI 285 (Poor)" in output
    assert "database untouched" in output
    assert not (tmp_path / "does_not_exist.db").exists(), "the simulator must not create files"


def test_cli_simulator_can_use_another_city(capsys):
    code = alerts.main(["--simulate-aqi", "420", "--simulate-city", "Mumbai"])

    output = capsys.readouterr().out
    assert code == 0
    assert "Mumbai" in output
    assert "Severe" in output


def test_cli_returns_zero_when_threshold_is_not_crossed(tmp_path, capsys):
    connection = seed(tmp_path, [("2026-11-20T23:00:00Z", 50)])
    connection.close()

    code = alerts.main(["--db", str(tmp_path / "alerts.db"), "--dry-run"])

    assert code == 0
    assert "No cities above" in capsys.readouterr().out


def test_cli_relaxed_mode_stays_green_without_credentials(polluted, tmp_path, capsys, monkeypatch):
    clean_env(monkeypatch)

    code = alerts.main(["--db", str(tmp_path / "alerts.db")])

    assert code == 0
    assert "not configured" in capsys.readouterr().out


def test_cli_dry_run_never_needs_credentials(polluted, tmp_path, capsys, monkeypatch):
    clean_env(monkeypatch)

    code = alerts.main(
        ["--db", str(tmp_path / "alerts.db"), "--dry-run", "--require-credentials"]
    )

    assert code == 0, "--dry-run never sends, so credentials are irrelevant"
    capsys.readouterr()


def test_cli_strict_mode_exits_two_without_credentials(polluted, tmp_path, capsys, monkeypatch):
    clean_env(monkeypatch)

    code = alerts.main(["--db", str(tmp_path / "alerts.db"), "--require-credentials"])

    assert code == 2
    assert "not configured" in capsys.readouterr().out


# --------------------------------------------------------------------------
# 8. Database helpers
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
        polluted, city="Delhi", observed_at="2026-11-20T23:00:00Z",
        aqi=250, pm2_5=156.5, status="sent",
    )
    assert alert_id >= 1


# --------------------------------------------------------------------------
# 9. The workflow itself (a typo here silently stops all automation)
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


def test_workflow_reads_the_email_secrets():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "secrets.ALERT_EMAIL_FROM" in text
    assert "secrets.ALERT_EMAIL_TO" in text
    assert "secrets.ALERT_EMAIL_PASSWORD" in text
    assert "secrets.TELEGRAM" not in text, "the Telegram channel was replaced by email"
    assert "--simulate-aqi" in text, "unconfigured forks must rehearse instead of failing"


def test_env_example_documents_the_email_keys():
    text = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "ALERT_EMAIL_FROM=" in text
    assert "ALERT_EMAIL_TO=" in text
    assert "ALERT_EMAIL_PASSWORD=" in text
    assert "TELEGRAM" not in text

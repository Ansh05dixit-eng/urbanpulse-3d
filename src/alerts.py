"""Phase 4 - email alerts with a cooldown and an offline simulator.

WHY THIS FILE EXISTS
--------------------
A dashboard nobody opens is not monitoring. This module turns the database into
an *action*: every 6 hours the GitHub Action checks the newest reading per city
and emails you when AQI crosses 200 ("Poor").

Why email instead of a chat bot: an inbox is the one alert channel every
student already has. No signup, no bot to host, no monthly bill - and Python
ships the SMTP client in the standard library, so this file adds zero
dependencies (``smtplib`` + ``email.message`` are built in).

Two production problems this solves, and both get asked about in interviews:

1. ALERT FATIGUE - without a cooldown the same polluted city alerts every run
   and you stop reading them. Every delivery is written to ``alerts_sent`` and
   a city is suppressed for ``ALERT_COOLDOWN_HOURS`` (default 6) after a *sent*
   alert. Failed deliveries never create a cooldown, so a network blip cannot
   swallow the next real alert.
2. TESTING WITHOUT SPAMMING - ``--dry-run`` prints the exact message and sends
   nothing; ``--simulate-aqi 285`` builds a fake alert with no database and no
   network at all. You can rehearse the whole alert path for free, and dry runs
   never write to the database, so testing can never fake a cooldown.

Each message is sent as multipart/alternative: a plain-text part (readable in
any client, greppable in logs) and an HTML part (a coloured table). Sending
both is what real notification systems do - some clients block HTML, and some
readers only look at the HTML.

Credentials (never commit them):
    ALERT_EMAIL_FROM      the mailbox that sends, e.g. you@gmail.com
    ALERT_EMAIL_TO        where the alert lands (can be the same address)
    ALERT_EMAIL_PASSWORD  an app password, NOT your normal account password
    ALERT_SMTP_HOST       optional, default smtp.gmail.com
    ALERT_SMTP_PORT       optional, default 465 (SSL); 587 switches to STARTTLS

Run it:
    python -m src.alerts --dry-run                 # read DB, print, send nothing
    python -m src.alerts --simulate-aqi 285        # offline rehearsal
    python -m src.alerts                           # real email if .env is set
"""

from __future__ import annotations

import argparse
import html
import logging
import os
import smtplib
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from typing import Mapping, Sequence

import pandas as pd
from dotenv import load_dotenv

from src import config, db

logger = logging.getLogger(__name__)

FROM_ENV = "ALERT_EMAIL_FROM"
TO_ENV = "ALERT_EMAIL_TO"
PASSWORD_ENV = "ALERT_EMAIL_PASSWORD"
HOST_ENV = "ALERT_SMTP_HOST"
PORT_ENV = "ALERT_SMTP_PORT"

DEFAULT_SMTP_HOST = "smtp.gmail.com"
DEFAULT_SMTP_PORT = 465          # 465 = implicit TLS, 587 = STARTTLS
STARTTLS_PORT = 587


class AlertError(RuntimeError):
    """Raised when an alert cannot be built or delivered."""


class EmailError(AlertError):
    """Raised when the SMTP server refuses the message or cannot be reached."""


# --------------------------------------------------------------------------
# 1. Connection settings
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class EmailSettings:
    """Everything needed to log in and send one message."""

    sender: str
    recipient: str
    password: str
    host: str = DEFAULT_SMTP_HOST
    port: int = DEFAULT_SMTP_PORT

    @property
    def use_ssl(self) -> bool:
        """Port 465 speaks TLS from the first byte; 587 upgrades with STARTTLS."""
        return self.port != STARTTLS_PORT

    @property
    def is_configured(self) -> bool:
        """True only when a message could actually be sent."""
        return bool(self.sender and self.recipient and self.password)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "EmailSettings":
        """Read the five variables, with a clear error for a broken port.

        GitHub Actions passes unset secrets as empty strings, which is exactly
        what ``is_configured`` expects: the run then rehearses offline instead
        of failing.
        """
        source = os.environ if env is None else env

        raw_port = (source.get(PORT_ENV) or "").strip()
        port = DEFAULT_SMTP_PORT
        if raw_port:
            try:
                port = int(raw_port)
            except ValueError as exc:
                raise EmailError(
                    f"{PORT_ENV} must be a number such as 465 or 587, got {raw_port!r}"
                ) from exc
            if not 1 <= port <= 65535:
                raise EmailError(f"{PORT_ENV} must be between 1 and 65535, got {port}")

        return cls(
            sender=(source.get(FROM_ENV) or "").strip(),
            recipient=(source.get(TO_ENV) or "").strip(),
            password=(source.get(PASSWORD_ENV) or "").strip(),
            host=(source.get(HOST_ENV) or DEFAULT_SMTP_HOST).strip(),
            port=port,
        )


# --------------------------------------------------------------------------
# 2. What counts as an alert
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class AlertCandidate:
    """One city that crossed the threshold, ready to be formatted."""

    city: str
    observed_at: str
    aqi: float
    pm2_5: float | None
    band: str

    def to_row(self) -> dict:
        return {
            "city": self.city,
            "observed_at": self.observed_at,
            "aqi": self.aqi,
            "pm2_5": self.pm2_5,
            "band": self.band,
        }


def candidate_from_reading(city: str, observed_at: str, aqi: float, pm2_5: float | None) -> AlertCandidate:
    """Build a candidate and attach its CPCB band name."""
    return AlertCandidate(
        city=city,
        observed_at=str(observed_at),
        aqi=float(aqi),
        pm2_5=None if pm2_5 is None or pd.isna(pm2_5) else float(pm2_5),
        band=config.aqi_band(float(aqi)),
    )


def candidates_from_db(
    connection: sqlite3.Connection,
    threshold: float = config.ALERT_AQI_THRESHOLD,
) -> list[AlertCandidate]:
    """Every city whose *latest* reading is above the threshold, worst first."""
    frame = db.get_alert_candidates(connection, threshold=threshold)
    return [
        candidate_from_reading(
            city=str(record.city),
            observed_at=str(record.observed_at),
            aqi=float(record.us_aqi),
            pm2_5=None if pd.isna(record.pm2_5) else float(record.pm2_5),
        )
        for record in frame.itertuples(index=False)
    ]


# --------------------------------------------------------------------------
# 3. Message formatting
# --------------------------------------------------------------------------
def build_subject(
    candidates: Sequence[AlertCandidate],
    *,
    threshold: float = config.ALERT_AQI_THRESHOLD,
) -> str:
    """One-line subject so the inbox preview already tells you the answer.

    Empty for no candidates: an email with nothing to say must never be sent.
    """
    if not candidates:
        return ""

    worst = max(candidates, key=lambda candidate: candidate.aqi)
    if len(candidates) == 1:
        return f"[UrbanPulse] {worst.city} AQI {worst.aqi:.0f} ({worst.band})"
    return (
        f"[UrbanPulse] {len(candidates)} cities above AQI {threshold:.0f} "
        f"- {worst.city} worst at {worst.aqi:.0f}"
    )


def build_alert_text(
    candidates: Sequence[AlertCandidate],
    *,
    threshold: float = config.ALERT_AQI_THRESHOLD,
    total_cities: int | None = None,
    generated_at: datetime | None = None,
) -> str:
    """Render the plain-text body. Pure function, so it is trivial to test."""
    if not candidates:
        return ""

    stamp = generated_at or datetime.now(timezone.utc)
    lines = [
        "URBANPULSE AIR QUALITY ALERT",
        f"Generated: {stamp.strftime('%Y-%m-%d %H:%M')} UTC",
        f"Threshold: AQI above {threshold:.0f}",
        "",
    ]
    for candidate in candidates:
        pm_text = "n/a" if candidate.pm2_5 is None else f"{candidate.pm2_5:.1f}"
        # AQI is always 0-500, so a 3-wide field keeps the columns aligned
        # without ever producing a double space after "AQI".
        lines.append(
            f"{candidate.city:<10} AQI {candidate.aqi:>3.0f}  {candidate.band:<12} "
            f"PM2.5 {pm_text:>6} ug/m3"
        )
        lines.append(f"{'':<10} latest reading {candidate.observed_at}")

    lines.append("")
    if total_cities:
        lines.append(f"{len(candidates)} of {total_cities} tracked cities above the threshold.")
    else:
        lines.append(f"{len(candidates)} cities above the threshold.")
    lines.append("Source: Open-Meteo (free) | urbanpulse-3d")
    return "\n".join(lines)


def build_alert_html(
    candidates: Sequence[AlertCandidate],
    *,
    threshold: float = config.ALERT_AQI_THRESHOLD,
    total_cities: int | None = None,
    generated_at: datetime | None = None,
) -> str:
    """The HTML twin of ``build_alert_text``.

    Rules that matter in email (not web) development:

    * every style is inline - mail clients strip <style> blocks;
    * a simple <table> layout, because flexbox support in Outlook is a lottery;
    * ``html.escape`` on every city name: a database value must never be able
      to inject markup into a message.
    """
    if not candidates:
        return ""

    stamp = generated_at or datetime.now(timezone.utc)
    rows = []
    for candidate in candidates:
        colour = config.aqi_colour(candidate.aqi)
        pm_text = "n/a" if candidate.pm2_5 is None else f"{candidate.pm2_5:.1f}"
        rows.append(
            f"""
            <tr>
              <td style="padding:10px 12px;border-bottom:1px solid #1f3350;font-weight:600">
                {html.escape(candidate.city)}
              </td>
              <td style="padding:10px 12px;border-bottom:1px solid #1f3350">
                <span style="display:inline-block;padding:2px 10px;border-radius:999px;
                             background:{colour};color:#ffffff;font-weight:700">
                  {candidate.aqi:.0f}
                </span>
              </td>
              <td style="padding:10px 12px;border-bottom:1px solid #1f3350">
                {html.escape(candidate.band)}
              </td>
              <td style="padding:10px 12px;border-bottom:1px solid #1f3350">
                {pm_text} ug/m3
              </td>
              <td style="padding:10px 12px;border-bottom:1px solid #1f3350;color:#9fb4cd;
                         font-size:12px">
                {html.escape(candidate.observed_at)}
              </td>
            </tr>
            """
        )

    count_line = (
        f"{len(candidates)} of {total_cities} tracked cities are above the threshold."
        if total_cities
        else f"{len(candidates)} cities are above the threshold."
    )

    return f"""<!doctype html>
<html>
  <body style="margin:0;padding:24px;background:#0a111c;
               font-family:Segoe UI,Helvetica,Arial,sans-serif;color:#e8f2ff">
    <table role="presentation" cellpadding="0" cellspacing="0" width="100%"
           style="max-width:640px;margin:0 auto;background:#101c2e;border:1px solid #1f3350;
                  border-radius:14px;overflow:hidden">
      <tr>
        <td style="padding:22px 24px;background:linear-gradient(135deg,#16294a,#0d1726)">
          <div style="font-size:12px;letter-spacing:2px;color:#8ba6c4">URBANPULSE 2.0</div>
          <div style="font-size:22px;font-weight:700;margin-top:6px">
            Air quality alert
          </div>
          <div style="font-size:13px;color:#9fb4cd;margin-top:6px">
            {stamp.strftime('%d %b %Y, %H:%M')} UTC &middot; threshold AQI {threshold:.0f}
          </div>
        </td>
      </tr>
      <tr>
        <td style="padding:8px 12px">
          <table role="presentation" cellpadding="0" cellspacing="0" width="100%"
                 style="border-collapse:collapse;font-size:14px">
            <tr style="color:#8ba6c4;font-size:12px;text-transform:uppercase">
              <th align="left" style="padding:10px 12px">City</th>
              <th align="left" style="padding:10px 12px">AQI</th>
              <th align="left" style="padding:10px 12px">CPCB band</th>
              <th align="left" style="padding:10px 12px">PM2.5</th>
              <th align="left" style="padding:10px 12px">Latest reading (UTC)</th>
            </tr>
            {''.join(rows)}
          </table>
        </td>
      </tr>
      <tr>
        <td style="padding:16px 24px;border-top:1px solid #1f3350;font-size:13px;
                   color:#9fb4cd">
          {count_line}<br />
          Source: Open-Meteo (free) &middot; urbanpulse-3d
        </td>
      </tr>
    </table>
  </body>
</html>"""


# --------------------------------------------------------------------------
# 4. Cooldown: which cities still deserve a message?
# --------------------------------------------------------------------------
def select_alerts(
    connection: sqlite3.Connection,
    *,
    threshold: float = config.ALERT_AQI_THRESHOLD,
    cooldown_hours: int = config.ALERT_COOLDOWN_HOURS,
    now: datetime | None = None,
) -> tuple[list[AlertCandidate], list[dict]]:
    """Split candidates into (to_send, suppressed) using the alert log.

    A city is suppressed when a *successful* alert for it was logged within the
    cooldown window. The reason is returned so the CLI can explain itself -
    "silence" must never be mysterious.
    """
    if cooldown_hours < 0:
        raise AlertError("cooldown_hours cannot be negative")

    moment = now or datetime.now(timezone.utc)
    cutoff = (moment - timedelta(hours=cooldown_hours)).strftime("%Y-%m-%dT%H:%M:%SZ")

    to_send: list[AlertCandidate] = []
    suppressed: list[dict] = []

    for candidate in candidates_from_db(connection, threshold=threshold):
        last = db.get_last_alert(
            connection, candidate.city, since=cutoff if cooldown_hours else None
        )
        if last is None:
            to_send.append(candidate)
        else:
            suppressed.append(
                {
                    "city": candidate.city,
                    "aqi": candidate.aqi,
                    "reason": f"already alerted at {last['sent_at']} (cooldown {cooldown_hours}h)",
                }
            )
    return to_send, suppressed


# --------------------------------------------------------------------------
# 5. Delivery over SMTP
# --------------------------------------------------------------------------
def _open_smtp(settings: EmailSettings, timeout: int):
    """Connect to the mail server, using TLS either implicitly or via STARTTLS."""
    if settings.use_ssl:
        return smtplib.SMTP_SSL(settings.host, settings.port, timeout=timeout)

    client = smtplib.SMTP(settings.host, settings.port, timeout=timeout)
    client.ehlo()
    client.starttls()      # upgrade the plain connection to TLS before login
    client.ehlo()
    return client


def send_email(
    text: str,
    *,
    settings: EmailSettings,
    subject: str,
    html_body: str | None = None,
    smtp_factory=None,
    timeout: int = 30,
) -> dict:
    """Send one alert email and return ``{"ok": True, "message_id": ...}``.

    ``smtp_factory`` lets the tests pass a fake client: the whole delivery path
    (login, message building, error wrapping) is exercised with no network.

    Raises EmailError for every failure mode - not configured, empty body,
    authentication refused, connection refused, server rejected the message.
    The caller decides what to log; this function never fails silently.
    """
    if not settings.is_configured:
        raise AlertError(
            f"{FROM_ENV}, {TO_ENV} and {PASSWORD_ENV} are required to send email"
        )
    if not text.strip():
        raise AlertError("refusing to send an empty alert message")
    if not subject.strip():
        raise AlertError("refusing to send an email without a subject")

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = settings.sender
    message["To"] = settings.recipient
    message["Date"] = formatdate(localtime=False)
    message_id = make_msgid(domain="urbanpulse.local")
    message["Message-ID"] = message_id

    message.set_content(text)
    if html_body:
        message.add_alternative(html_body, subtype="html")

    try:
        client = smtp_factory(settings, timeout) if smtp_factory else _open_smtp(settings, timeout)
        try:
            client.login(settings.sender, settings.password)
            client.send_message(message)
        finally:
            try:
                client.quit()
            except Exception:  # noqa: BLE001 - a failed quit must not mask the send
                pass
    except (smtplib.SMTPException, OSError) as exc:
        raise EmailError(f"SMTP delivery failed: {exc}") from exc

    return {"ok": True, "message_id": message_id}


# --------------------------------------------------------------------------
# 6. One full alert run (used by the CLI and by the tests)
# --------------------------------------------------------------------------
def run(
    connection: sqlite3.Connection,
    *,
    threshold: float = config.ALERT_AQI_THRESHOLD,
    cooldown_hours: int = config.ALERT_COOLDOWN_HOURS,
    dry_run: bool = False,
    settings: EmailSettings | None = None,
    smtp_factory=None,
    now: datetime | None = None,
    total_cities: int | None = None,
) -> dict:
    """Check, format, optionally send, and always explain the outcome.

    Returns ``{"status": ..., "sent": n, "candidates": [...],
    "suppressed": [...], "text": str | None, "error": str | None}``.

    Status values:
        no_alerts               nothing above the threshold
        dry_run                 message built and printed, nothing sent
        skipped_no_credentials  alerts exist but email is not configured yet
        ok                      delivered and logged
        failed                  the mail server refused it (logged as 'failed')
    """
    candidates, suppressed = select_alerts(
        connection, threshold=threshold, cooldown_hours=cooldown_hours, now=now
    )
    summary = {
        "status": "no_alerts",
        "sent": 0,
        "candidates": [candidate.to_row() for candidate in candidates],
        "suppressed": suppressed,
        "text": None,
        "error": None,
    }
    if not candidates:
        return summary

    summary["text"] = build_alert_text(
        candidates,
        threshold=threshold,
        total_cities=total_cities if total_cities is not None else len(config.CITIES),
        generated_at=now,
    )

    if dry_run:
        summary["status"] = "dry_run"
        return summary

    if settings is None or not settings.is_configured:
        summary["status"] = "skipped_no_credentials"
        return summary

    try:
        result = send_email(
            summary["text"],
            settings=settings,
            subject=build_subject(candidates, threshold=threshold),
            html_body=build_alert_html(
                candidates,
                threshold=threshold,
                total_cities=total_cities if total_cities is not None else len(config.CITIES),
                generated_at=now,
            ),
            smtp_factory=smtp_factory,
        )
    except AlertError as exc:
        summary["status"] = "failed"
        summary["error"] = str(exc)
        for candidate in candidates:
            db.record_alert(
                connection,
                city=candidate.city,
                observed_at=candidate.observed_at,
                aqi=candidate.aqi,
                pm2_5=candidate.pm2_5,
                status="failed",
                note=str(exc)[:200],
            )
        return summary

    for candidate in candidates:
        db.record_alert(
            connection,
            city=candidate.city,
            observed_at=candidate.observed_at,
            aqi=candidate.aqi,
            pm2_5=candidate.pm2_5,
            status="sent",
            message_id=result.get("message_id"),
        )
    summary["status"] = "ok"
    summary["sent"] = len(candidates)
    return summary


# --------------------------------------------------------------------------
# 7. CLI
# --------------------------------------------------------------------------
def _print_summary(summary: Mapping, *, dry_run: bool) -> None:
    status = summary["status"]

    if status == "no_alerts":
        print("No cities above the AQI threshold - nothing to send.")
        return

    print(("[DRY RUN] Nothing will be sent.\n" if dry_run else "") + str(summary["text"]) + "\n")

    if summary["suppressed"]:
        print("Suppressed by cooldown:")
        for item in summary["suppressed"]:
            print(f"  {item['city']}: {item['reason']}")

    if status == "dry_run":
        print("\n[dry-run] message formatted, no email sent.")
    elif status == "skipped_no_credentials":
        print(
            f"\n[skipped] alert not sent: {FROM_ENV} / {TO_ENV} / {PASSWORD_ENV} "
            "are not configured.\n"
            "Add them to .env locally or to GitHub repository secrets."
        )
    elif status == "ok":
        print(f"\n[sent] {summary['sent']} city alert(s) emailed.")
    elif status == "failed":
        print(f"\n[failed] the mail server did not accept the alert: {summary['error']}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Email AQI alerts over SMTP.")
    parser.add_argument("--db", default=str(config.DB_PATH))
    parser.add_argument("--threshold", type=float, default=config.ALERT_AQI_THRESHOLD)
    parser.add_argument("--cooldown-hours", type=int, default=config.ALERT_COOLDOWN_HOURS)
    parser.add_argument("--dry-run", action="store_true",
                        help="format and print the alert, send nothing, write nothing")
    parser.add_argument("--simulate-aqi", type=float, default=None,
                        help="offline rehearsal: build an alert for this AQI, no DB, no network")
    parser.add_argument("--simulate-city", default="Delhi")
    parser.add_argument("--simulate-pm25", type=float, default=None)
    parser.add_argument("--require-credentials", action="store_true",
                        help="exit 2 when alerts exist but email is not configured")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    load_dotenv()   # reads a local .env if one exists; GitHub Actions uses secrets

    # ---- offline simulator: no database, no network, no side effects ------
    if args.simulate_aqi is not None:
        candidate = candidate_from_reading(
            args.simulate_city,
            db.utc_now_iso(),
            args.simulate_aqi,
            args.simulate_pm25,
        )
        text = build_alert_text(
            [candidate], threshold=args.threshold, total_cities=len(config.CITIES)
        )
        print(f"[DRY RUN] Simulated alert for {args.simulate_city} - nothing sent, "
              "database untouched.\n")
        print(f"Subject: {build_subject([candidate], threshold=args.threshold)}\n")
        print(text)
        return 0

    connection = db.connect(args.db)
    db.init_db(connection)
    try:
        summary = run(
            connection,
            threshold=args.threshold,
            cooldown_hours=args.cooldown_hours,
            dry_run=args.dry_run,
            settings=EmailSettings.from_env(),
        )
    finally:
        connection.close()

    _print_summary(summary, dry_run=args.dry_run)

    if summary["status"] == "failed":
        return 1
    if summary["status"] == "skipped_no_credentials" and args.require_credentials:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

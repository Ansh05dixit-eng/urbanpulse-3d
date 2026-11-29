"""Phase 4 - Telegram alerts with a cooldown and an offline simulator.

WHY THIS FILE EXISTS
--------------------
A dashboard nobody opens is not monitoring. This module turns the database into
an *action*: every 6 hours the GitHub Action checks the newest reading per city
and pings Telegram when AQI crosses 200 ("Poor").

Two production problems this solves, and both get asked about in interviews:

1. ALERT FATIGUE - without a cooldown the same polluted city alerts every run
   and people mute the bot. Every delivery is written to ``alerts_sent`` and a
   city is suppressed for ``ALERT_COOLDOWN_HOURS`` (default 6) after a *sent*
   alert. Failed deliveries never create a cooldown, so a network blip cannot
   swallow the next real alert.
2. TESTING WITHOUT SPAMMING - ``--dry-run`` prints the exact message and sends
   nothing; ``--simulate-aqi 285`` builds a fake alert with no database and no
   network at all. You can rehearse the whole alert path for free.

Credentials (never commit them):
    TELEGRAM_BOT_TOKEN  - from @BotFather
    TELEGRAM_CHAT_ID    - from @userinfobot, or the channel id

Run it:
    python -m src.alerts --dry-run                     # read DB, print, send nothing
    python -m src.alerts --simulate-aqi 285            # offline rehearsal
    python -m src.alerts                                # real send if .env is set
"""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Mapping, Sequence

import pandas as pd
import requests
from dotenv import load_dotenv

from src import config, db

logger = logging.getLogger(__name__)

TELEGRAM_API = "https://api.telegram.org/bot{token}/sendMessage"
TOKEN_ENV = "TELEGRAM_BOT_TOKEN"
CHAT_ENV = "TELEGRAM_CHAT_ID"


class AlertError(RuntimeError):
    """Raised when an alert cannot be built or delivered."""


class TelegramError(AlertError):
    """Raised when Telegram rejects the message or cannot be reached."""


# --------------------------------------------------------------------------
# 1. What counts as an alert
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
# 2. Message formatting (plain text: no Markdown escaping bugs)
# --------------------------------------------------------------------------
def build_alert_text(
    candidates: Sequence[AlertCandidate],
    *,
    threshold: float = config.ALERT_AQI_THRESHOLD,
    total_cities: int | None = None,
    generated_at: datetime | None = None,
) -> str:
    """Render the Telegram message. Pure function, so it is trivial to test."""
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


# --------------------------------------------------------------------------
# 3. Cooldown: which cities still deserve a message?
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
# 4. Delivery
# --------------------------------------------------------------------------
def send_telegram(
    text: str,
    *,
    token: str,
    chat_id: str,
    session: requests.Session | None = None,
    timeout: int = 20,
) -> dict:
    """POST one message to the Telegram Bot API and return its result.

    Raises TelegramError for every failure mode: no credentials, network error,
    HTTP error, non-JSON body and ``{"ok": false}``. The caller decides what to
    log; this function never swallows a problem silently.
    """
    if not token or not chat_id:
        raise AlertError(f"both {TOKEN_ENV} and {CHAT_ENV} are required to send")
    if not text.strip():
        raise AlertError("refusing to send an empty alert message")

    client = session or requests.Session()
    url = TELEGRAM_API.format(token=token)

    try:
        response = client.post(
            url,
            json={"chat_id": chat_id, "text": text, "disable_web_page_preview": True},
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise TelegramError(f"network error talking to Telegram: {exc}") from exc

    if response.status_code >= 400:
        raise TelegramError(f"Telegram HTTP {response.status_code}: {response.text[:200]}")

    try:
        payload = response.json()
    except ValueError as exc:
        raise TelegramError("Telegram returned a non-JSON response") from exc

    if not payload.get("ok"):
        raise TelegramError(
            f"Telegram rejected the message: {payload.get('description', 'unknown error')}"
        )

    result = payload.get("result") or {}
    return {"ok": True, "message_id": result.get("message_id"), "date": result.get("date")}


# --------------------------------------------------------------------------
# 5. One full alert run (used by the CLI and by the tests)
# --------------------------------------------------------------------------
def run(
    connection: sqlite3.Connection,
    *,
    threshold: float = config.ALERT_AQI_THRESHOLD,
    cooldown_hours: int = config.ALERT_COOLDOWN_HOURS,
    dry_run: bool = False,
    token: str | None = None,
    chat_id: str | None = None,
    session: requests.Session | None = None,
    now: datetime | None = None,
    total_cities: int | None = None,
) -> dict:
    """Check, format, optionally send, and always explain the outcome.

    Returns ``{"status": ..., "sent": n, "candidates": [...],
    "suppressed": [...], "text": str | None, "error": str | None}``.

    Status values:
        no_alerts               nothing above the threshold
        dry_run                 message built and printed, nothing sent
        skipped_no_credentials  alerts exist but the bot is not configured yet
        ok                      delivered and logged
        failed                  Telegram refused it (logged as 'failed')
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

    if not token or not chat_id:
        summary["status"] = "skipped_no_credentials"
        return summary

    try:
        result = send_telegram(summary["text"], token=token, chat_id=chat_id, session=session)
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
            message_id=None if result.get("message_id") is None else str(result["message_id"]),
        )
    summary["status"] = "ok"
    summary["sent"] = len(candidates)
    return summary


# --------------------------------------------------------------------------
# 6. CLI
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
        print("\n[dry-run] message formatted, Telegram not called.")
    elif status == "skipped_no_credentials":
        print(
            f"\n[skipped] alert not sent: {TOKEN_ENV} / {CHAT_ENV} are not configured.\n"
            "Add them to .env locally or to GitHub repository secrets."
        )
    elif status == "ok":
        print(f"\n[sent] {summary['sent']} city alert(s) delivered to Telegram.")
    elif status == "failed":
        print(f"\n[failed] Telegram did not accept the alert: {summary['error']}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Send AQI alerts to Telegram.")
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
                        help="exit 2 when alerts exist but the bot is not configured")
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
            token=os.getenv(TOKEN_ENV),
            chat_id=os.getenv(CHAT_ENV),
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

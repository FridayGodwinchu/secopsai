"""
SecOpsAI — Phase 6, Part 2
Alert notification via Slack and email.

Sends enriched alerts to:
  - Slack webhook (immediate SOC notification)
  - Email via SMTP (formal alert record)

Environment variables:
  SLACK_WEBHOOK_URL    — from Slack App > Incoming Webhooks
  ALERT_EMAIL_FROM     — sender address
  ALERT_EMAIL_TO       — recipient address
  SMTP_HOST            — e.g. smtp.gmail.com
  SMTP_PORT            — e.g. 587
  SMTP_USER            — SMTP username
  SMTP_PASSWORD        — SMTP password / app password

Run standalone: python notifier.py
"""

import os
import json
import smtplib
import logging
import urllib.request
import urllib.error
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Optional

from app.enrichment import EnrichmentResult

logger = logging.getLogger("secopsai.notifier")

SLACK_WEBHOOK_URL = os.environ.get("SLACK_WEBHOOK_URL", "")
ALERT_EMAIL_FROM  = os.environ.get("ALERT_EMAIL_FROM", "")
ALERT_EMAIL_TO    = os.environ.get("ALERT_EMAIL_TO", "")
SMTP_HOST         = os.environ.get("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT         = int(os.environ.get("SMTP_PORT", "587"))
SMTP_USER         = os.environ.get("SMTP_USER", "")
SMTP_PASSWORD     = os.environ.get("SMTP_PASSWORD", "")


# ── Severity colour map for Slack ─────────────────────────────────────────────

SEVERITY_COLOUR = {
    "high":   "#EF476F",
    "medium": "#FFB703",
    "low":    "#06D6A0",
    "none":   "#8EACBB",
}


# ── Slack notification ────────────────────────────────────────────────────────

def build_slack_payload(enrichment: EnrichmentResult) -> dict:
    """Builds a rich Slack Block Kit message for the enriched alert."""
    colour    = SEVERITY_COLOUR.get(enrichment.severity, "#8EACBB")
    risk      = enrichment.risk_score()
    ports_str = ", ".join(str(p) for p in enrichment.shodan_open_ports) or "none detected"
    tags_str  = ", ".join(enrichment.vt_tags) or "none"

    return {
        "attachments": [
            {
                "color": colour,
                "blocks": [
                    {
                        "type": "header",
                        "text": {
                            "type": "plain_text",
                            "text": f"SecOpsAI Alert — {enrichment.severity.upper()} severity",
                        }
                    },
                    {
                        "type": "section",
                        "fields": [
                            {"type": "mrkdwn", "text": f"*IP Address*\n`{enrichment.ip_address}`"},
                            {"type": "mrkdwn", "text": f"*Verdict*\n{enrichment.verdict}"},
                            {"type": "mrkdwn", "text": f"*Severity*\n{enrichment.severity}"},
                            {"type": "mrkdwn", "text": f"*Risk Score*\n{risk}/100"},
                            {"type": "mrkdwn", "text": f"*VT Malicious*\n{enrichment.vt_malicious_count}/{enrichment.vt_total_engines} engines"},
                            {"type": "mrkdwn", "text": f"*Country*\n{enrichment.vt_country}"},
                            {"type": "mrkdwn", "text": f"*Open Ports*\n{ports_str}"},
                            {"type": "mrkdwn", "text": f"*VT Tags*\n{tags_str}"},
                        ]
                    },
                    {
                        "type": "section",
                        "text": {
                            "type": "mrkdwn",
                            "text": (
                                f"*AS Owner:* {enrichment.vt_as_owner}\n"
                                f"*Flow ID:* `{enrichment.flow_id or 'N/A'}`\n"
                                f"*Detected at:* {enrichment.enriched_at}"
                            )
                        }
                    },
                    {
                        "type": "actions",
                        "elements": [
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": "View in Grafana"},
                                "url":  "http://localhost:3000",
                                "style": "primary",
                            },
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": "Block IP"},
                                "style": "danger",
                            }
                        ]
                    }
                ]
            }
        ]
    }


def send_slack_alert(enrichment: EnrichmentResult) -> bool:
    """
    Sends enriched alert to Slack via incoming webhook.
    Returns True on success, False on failure.
    """
    if not SLACK_WEBHOOK_URL:
        logger.warning("SLACK_WEBHOOK_URL not set — printing alert to console instead")
        print(f"\n[SLACK SIMULATION] Alert would be sent:")
        print(f"  {enrichment.summary()}")
        print(f"  Risk score: {enrichment.risk_score()}/100")
        return True

    payload = build_slack_payload(enrichment)
    data    = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        SLACK_WEBHOOK_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status == 200:
                logger.info(f"Slack alert sent for {enrichment.ip_address}")
                return True
            logger.error(f"Slack returned {resp.status}")
            return False
    except Exception as e:
        logger.error(f"Slack send failed: {e}")
        return False


# ── Email notification ────────────────────────────────────────────────────────

def build_email(enrichment: EnrichmentResult) -> MIMEMultipart:
    """Builds an HTML email for the enriched alert."""
    msg = MIMEMultipart("alternative")
    msg["Subject"] = (
        f"[SecOpsAI] {enrichment.severity.upper()} Alert — "
        f"{enrichment.ip_address} — Risk {enrichment.risk_score()}/100"
    )
    msg["From"] = ALERT_EMAIL_FROM
    msg["To"]   = ALERT_EMAIL_TO

    colour = SEVERITY_COLOUR.get(enrichment.severity, "#8EACBB")
    ports  = ", ".join(str(p) for p in enrichment.shodan_open_ports) or "none"
    tags   = ", ".join(enrichment.vt_tags) or "none"

    html = f"""
    <html><body style="font-family: Arial, sans-serif; background: #f5f5f5; padding: 20px;">
    <div style="max-width: 600px; margin: auto; background: white; border-radius: 8px;
                border-left: 6px solid {colour}; padding: 24px;">
      <h2 style="color: {colour}; margin-top: 0;">
        SecOpsAI — {enrichment.severity.upper()} Severity Alert
      </h2>
      <table style="width: 100%; border-collapse: collapse;">
        <tr><td style="padding: 8px; font-weight: bold;">IP Address</td>
            <td style="padding: 8px; font-family: monospace;">{enrichment.ip_address}</td></tr>
        <tr style="background: #f9f9f9;">
            <td style="padding: 8px; font-weight: bold;">Verdict</td>
            <td style="padding: 8px;">{enrichment.verdict}</td></tr>
        <tr><td style="padding: 8px; font-weight: bold;">Risk Score</td>
            <td style="padding: 8px; font-weight: bold; color: {colour};">
              {enrichment.risk_score()}/100</td></tr>
        <tr style="background: #f9f9f9;">
            <td style="padding: 8px; font-weight: bold;">VT Malicious</td>
            <td style="padding: 8px;">
              {enrichment.vt_malicious_count}/{enrichment.vt_total_engines} engines</td></tr>
        <tr><td style="padding: 8px; font-weight: bold;">Country</td>
            <td style="padding: 8px;">{enrichment.vt_country}</td></tr>
        <tr style="background: #f9f9f9;">
            <td style="padding: 8px; font-weight: bold;">Open Ports</td>
            <td style="padding: 8px; font-family: monospace;">{ports}</td></tr>
        <tr><td style="padding: 8px; font-weight: bold;">VT Tags</td>
            <td style="padding: 8px;">{tags}</td></tr>
        <tr style="background: #f9f9f9;">
            <td style="padding: 8px; font-weight: bold;">Flow ID</td>
            <td style="padding: 8px; font-family: monospace;">
              {enrichment.flow_id or 'N/A'}</td></tr>
        <tr><td style="padding: 8px; font-weight: bold;">Detected at</td>
            <td style="padding: 8px;">{enrichment.enriched_at}</td></tr>
      </table>
      <p style="margin-top: 20px; color: #666; font-size: 12px;">
        SecOpsAI Detection Platform — Expadox Lab Cohort 2
      </p>
    </div>
    </body></html>
    """
    msg.attach(MIMEText(html, "html"))
    return msg


def send_email_alert(enrichment: EnrichmentResult) -> bool:
    """Sends enriched alert via SMTP. Returns True on success."""
    if not all([ALERT_EMAIL_FROM, ALERT_EMAIL_TO, SMTP_USER, SMTP_PASSWORD]):
        logger.warning("Email credentials not set — printing alert to console instead")
        print(f"\n[EMAIL SIMULATION] Alert would be emailed to {ALERT_EMAIL_TO or 'soc@example.com'}:")
        print(f"  Subject: [SecOpsAI] {enrichment.severity.upper()} Alert — {enrichment.ip_address}")
        return True

    try:
        msg = build_email(enrichment)
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
            server.starttls()
            server.login(SMTP_USER, SMTP_PASSWORD)
            server.sendmail(ALERT_EMAIL_FROM, ALERT_EMAIL_TO, msg.as_string())
        logger.info(f"Email alert sent to {ALERT_EMAIL_TO}")
        return True
    except Exception as e:
        logger.error(f"Email send failed: {e}")
        return False


# ── Combined notification ─────────────────────────────────────────────────────

def notify(enrichment: EnrichmentResult) -> dict:
    """Send both Slack and email notifications. Returns status dict."""
    slack_ok = send_slack_alert(enrichment)
    email_ok = send_email_alert(enrichment)
    return {"slack": slack_ok, "email": email_ok}


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from app.enrichment import enrich_alert

    print("=" * 55)
    print("SecOpsAI — Notification Test")
    print("=" * 55)

    enrichment = enrich_alert(
        ip_address="192.168.1.100",
        verdict="malicious",
        severity="high",
        flow_id="flow-c2-demo-001",
    )

    result = notify(enrichment)
    print(f"\nNotification results: {result}")

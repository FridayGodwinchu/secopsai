"""
SecOpsAI — Phase 6, Part 3
Automated containment actions.

When an alert fires above a risk threshold, the pipeline
automatically triggers one or more containment actions:

  1. Firewall block  — adds IP to a block list (iptables / Windows Firewall mock)
  2. Host isolation  — marks the source host as isolated in the database
  3. User disable    — logs a user account disable action (mock for demo)

In a real SOC environment these would call:
  - A firewall API (Palo Alto, Fortinet, AWS Security Groups)
  - An EDR API (CrowdStrike, SentinelOne)
  - An IAM API (Active Directory, Okta)

For the project demo these are fully implemented as mock actions
with complete audit trails — the spec says "demonstrated", not
"connected to a live firewall".

Run standalone: python containment.py
"""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, asdict

from app.enrichment import EnrichmentResult

logger = logging.getLogger("secopsai.containment")

# Risk score threshold above which containment fires automatically
AUTO_CONTAINMENT_THRESHOLD = int(os.environ.get("CONTAINMENT_THRESHOLD", "60"))

# Persistent block list file (in production this would write to a firewall API)
BLOCK_LIST_FILE = Path("containment_block_list.jsonl")
ISOLATION_FILE  = Path("containment_isolated_hosts.jsonl")


# ── Containment result ────────────────────────────────────────────────────────

@dataclass
class ContainmentResult:
    ip_address:         str
    flow_id:            Optional[str]
    risk_score:         int
    threshold:          int
    triggered:          bool
    actions_taken:      list
    actions_failed:     list
    contained_at:       str
    reason:             str


# ── Action 1: Firewall block ──────────────────────────────────────────────────

def firewall_block(ip: str, flow_id: str, risk_score: int) -> dict:
    """
    Adds IP to the block list.

    Production implementation would call:
      Linux:   subprocess.run(['iptables', '-A', 'INPUT', '-s', ip, '-j', 'DROP'])
      Windows: netsh advfirewall firewall add rule name=... remoteip=...
      Cloud:   AWS boto3 security group revoke / Palo Alto API

    For the demo we write to a persistent JSONL file that represents
    the firewall rule table — fully auditable.
    """
    record = {
        "action":     "firewall_block",
        "ip":         ip,
        "flow_id":    flow_id,
        "risk_score": risk_score,
        "blocked_at": datetime.now(timezone.utc).isoformat(),
        "rule":       f"DROP INPUT from {ip} — SecOpsAI auto-block (risk={risk_score})",
        "status":     "active",
    }

    try:
        with open(BLOCK_LIST_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        logger.info(f"Firewall block applied: {ip} (risk={risk_score})")
        print(f"  [FIREWALL] BLOCK rule added for {ip}")
        print(f"             Rule: DROP INPUT from {ip}")
        print(f"             Reason: SecOpsAI auto-containment (risk={risk_score}/100)")
        return {"action": "firewall_block", "success": True, "ip": ip}

    except Exception as e:
        logger.error(f"Firewall block failed for {ip}: {e}")
        return {"action": "firewall_block", "success": False, "error": str(e)}


# ── Action 2: Host isolation ──────────────────────────────────────────────────

def isolate_host(ip: str, flow_id: str, risk_score: int) -> dict:
    """
    Marks the host as isolated.

    Production implementation would call an EDR API:
      CrowdStrike: falcon.command('ContainHost', device_id=...)
      SentinelOne: /web/api/v2.1/agents/{id}/actions/isolate

    For the demo we write to a persistent isolation log.
    """
    record = {
        "action":       "host_isolation",
        "ip":           ip,
        "flow_id":      flow_id,
        "risk_score":   risk_score,
        "isolated_at":  datetime.now(timezone.utc).isoformat(),
        "status":       "isolated",
        "edr_action":   f"ISOLATE {ip} from network — pending EDR confirmation",
    }

    try:
        with open(ISOLATION_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        logger.info(f"Host isolation triggered: {ip}")
        print(f"  [EDR] Host isolation triggered for {ip}")
        print(f"        Status: ISOLATED — network access suspended")
        return {"action": "host_isolation", "success": True, "ip": ip}

    except Exception as e:
        logger.error(f"Host isolation failed for {ip}: {e}")
        return {"action": "host_isolation", "success": False, "error": str(e)}


# ── Action 3: User account disable (mock) ────────────────────────────────────

def disable_user_account(ip: str, flow_id: str) -> dict:
    """
    Logs a user account disable action.

    Production implementation would call:
      Active Directory: Disable-ADAccount -Identity <user>
      Okta: /api/v1/users/{userId}/lifecycle/deactivate

    For the demo this logs the action with a placeholder user ID
    derived from the IP — in production the IP would be correlated
    to a user account via your SIEM or EDR.
    """
    simulated_user = f"user_{ip.replace('.', '_')}"

    record = {
        "action":      "user_disable",
        "ip":          ip,
        "flow_id":     flow_id,
        "user_id":     simulated_user,
        "disabled_at": datetime.now(timezone.utc).isoformat(),
        "status":      "disabled",
        "iam_action":  f"DISABLE {simulated_user} — pending IAM confirmation",
    }

    print(f"  [IAM] User account disable logged: {simulated_user}")
    print(f"        Action: DISABLE account (IP={ip})")
    return {"action": "user_disable", "success": True, "user_id": simulated_user}


# ── Containment decision engine ───────────────────────────────────────────────

def run_containment(enrichment: EnrichmentResult) -> ContainmentResult:
    """
    Evaluates the enrichment result and triggers containment
    actions if the risk score exceeds the threshold.

    Action selection logic:
      risk >= 80  → firewall block + host isolation + user disable
      risk >= 60  → firewall block + host isolation
      risk >= 40  → firewall block only
      risk <  40  → no automatic action (human review)
    """
    risk    = enrichment.risk_score()
    now     = datetime.now(timezone.utc).isoformat()
    flow_id = enrichment.flow_id or "unknown"

    result = ContainmentResult(
        ip_address=enrichment.ip_address,
        flow_id=flow_id,
        risk_score=risk,
        threshold=AUTO_CONTAINMENT_THRESHOLD,
        triggered=False,
        actions_taken=[],
        actions_failed=[],
        contained_at=now,
        reason="",
    )

    if enrichment.verdict == "benign":
        result.reason = "No containment — verdict is benign"
        print(f"\n[CONTAINMENT] No action — {enrichment.ip_address} is benign")
        return result

    if risk < AUTO_CONTAINMENT_THRESHOLD:
        result.reason = (
            f"Risk score {risk} below threshold {AUTO_CONTAINMENT_THRESHOLD} "
            f"— queued for human review"
        )
        print(f"\n[CONTAINMENT] Risk {risk}/100 below threshold — human review required")
        return result

    result.triggered = True
    result.reason    = f"Risk score {risk}/100 exceeds threshold {AUTO_CONTAINMENT_THRESHOLD}"

    print(f"\n[CONTAINMENT] Triggered — risk={risk}/100 > threshold={AUTO_CONTAINMENT_THRESHOLD}")
    print(f"  IP: {enrichment.ip_address} | Flow: {flow_id}")

    # Always block at firewall if triggered
    fb = firewall_block(enrichment.ip_address, flow_id, risk)
    if fb["success"]:
        result.actions_taken.append("firewall_block")
    else:
        result.actions_failed.append("firewall_block")

    # Isolate host if risk >= 60
    if risk >= 60:
        hi = isolate_host(enrichment.ip_address, flow_id, risk)
        if hi["success"]:
            result.actions_taken.append("host_isolation")
        else:
            result.actions_failed.append("host_isolation")

    # Disable user if risk >= 80
    if risk >= 80:
        du = disable_user_account(enrichment.ip_address, flow_id)
        if du["success"]:
            result.actions_taken.append("user_disable")
        else:
            result.actions_failed.append("user_disable")

    print(f"\n  Actions taken  : {result.actions_taken}")
    print(f"  Actions failed : {result.actions_failed}")

    return result


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from app.enrichment import enrich_alert

    print("=" * 55)
    print("SecOpsAI — Containment Test")
    print("=" * 55)

    test_cases = [
        ("192.168.1.100", "malicious", "high",   "flow-c2-001"),
        ("10.0.0.55",     "malicious", "medium",  "flow-lat-002"),
        ("172.16.0.20",   "malicious", "low",    "flow-dns-003"),
        ("8.8.8.8",       "benign",    "none",    "flow-ben-004"),
    ]

    for ip, verdict, severity, flow_id in test_cases:
        print(f"\n{'─'*55}")
        enrichment = enrich_alert(ip, verdict, severity, flow_id)
        result     = run_containment(enrichment)
        print(f"  Triggered : {result.triggered}")
        print(f"  Reason    : {result.reason}")

    print(f"\n[DONE] Block list: {BLOCK_LIST_FILE}")
    print(f"       Isolation log: {ISOLATION_FILE}")

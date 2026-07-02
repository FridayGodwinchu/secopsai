"""
SecOpsAI — Phase 6, Part 4
End-to-end alert pipeline.

This is the main pipeline that wires all Phase 6 components together:

  Detection fires → Enrichment (VT + Shodan) → Notification (Slack + Email)
  → Containment (firewall block / host isolation) → PostgreSQL storage

This script also runs the full LIVE DEMO scenario required by the spec:
  "inject malicious traffic → model fires → alert enriched →
   automated response executes"

Run: python pipeline.py
Run demo: python pipeline.py --demo
"""

import argparse
import json
import logging
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger("secopsai.pipeline")

API_BASE = "http://127.0.0.1:8000"
API_KEY  = "demo-key-soc-analyst"


# ── Step 1: Call the Detection API ───────────────────────────────────────────

def call_detection_api(features: dict, flow_id: str, source_ip: str) -> dict:
    """Sends flow features to the Phase 5 FastAPI detection service."""
    payload = json.dumps({
        "flow_id": flow_id,
        "features": features,
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{API_BASE}/v1/detect",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "X-API-Key": API_KEY,
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            result = json.loads(resp.read().decode())
            result["source_ip"] = source_ip
            return result
    except Exception as e:
        logger.error(f"Detection API call failed: {e}")
        return {"error": str(e), "verdict": "unknown", "severity": "none"}


# ── Step 2: Enrich the alert ─────────────────────────────────────────────────

def run_enrichment(detection: dict) -> object:
    """Calls the enrichment module with the detection result."""
    from app.enrichment import enrich_alert
    return enrich_alert(
        ip_address=detection.get("source_ip", "0.0.0.0"),
        verdict=detection.get("verdict", "unknown"),
        severity=detection.get("severity", "none"),
        flow_id=detection.get("flow_id"),
    )


# ── Step 3: Send notifications ────────────────────────────────────────────────

def run_notifications(enrichment) -> dict:
    """Sends Slack and email notifications."""
    from app.notifier import notify
    return notify(enrichment)


# ── Step 4: Run containment ───────────────────────────────────────────────────

def run_containment_action(enrichment) -> object:
    """Triggers automated containment based on risk score."""
    from app.containment import run_containment
    return run_containment(enrichment)


# ── Step 5: Store alert in PostgreSQL ────────────────────────────────────────

def store_alert(detection: dict, enrichment, containment) -> bool:
    """Stores the full alert record in PostgreSQL audit log."""
    record = {
        "logged_at":      datetime.now(timezone.utc).isoformat(),
        "flow_id":        detection.get("flow_id"),
        "source_ip":      detection.get("source_ip"),
        "verdict":        detection.get("verdict"),
        "severity":       detection.get("severity"),
        "risk_score":     enrichment.risk_score(),
        "vt_malicious":   enrichment.vt_malicious_count,
        "containment":    containment.actions_taken,
        "model_version":  detection.get("model_version"),
    }

    # Try PostgreSQL first
    try:
        import psycopg2
        DB_URL = "postgresql://secopsai_app:app_pass_change_in_prod@localhost:5432/secopsai"
        conn = psycopg2.connect(DB_URL)
        cur  = conn.cursor()
        cur.execute(
            """INSERT INTO audit_log (user_id, action, resource, detail)
               VALUES (%s, %s, %s, %s)""",
            ("pipeline", "alert_fired", "/v1/detect", json.dumps(record))
        )
        conn.commit()
        cur.close()
        conn.close()
        logger.info("Alert stored in PostgreSQL")
        return True
    except Exception as e:
        logger.warning(f"PostgreSQL unavailable ({e}) — writing to alert_log.jsonl")

    # Fallback to file
    with open("alert_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return True


# ── Full pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(features: dict, flow_id: str, source_ip: str) -> dict:
    """
    Runs the complete end-to-end alert pipeline for one flow.
    Returns a summary dict with all stage results.
    """
    start = time.perf_counter()
    print(f"\n{'='*60}")
    print(f"PIPELINE START — Flow: {flow_id} | IP: {source_ip}")
    print(f"{'='*60}")

    # Stage 1: Detect
    print(f"\n[1/4] Detection API...")
    detection = call_detection_api(features, flow_id, source_ip)
    print(f"  Verdict  : {detection.get('verdict')}")
    print(f"  Severity : {detection.get('severity')}")
    print(f"  Latency  : {detection.get('latency_ms')}ms")

    if detection.get("verdict") != "malicious":
        print(f"\n[PIPELINE] Benign traffic — no further action")
        return {"flow_id": flow_id, "verdict": "benign", "pipeline_ms": 0}

    # Stage 2: Enrich
    print(f"\n[2/4] Enrichment (VirusTotal + Shodan)...")
    enrichment = run_enrichment(detection)
    print(f"  Risk score : {enrichment.risk_score()}/100")
    print(f"  VT engines : {enrichment.vt_malicious_count}/{enrichment.vt_total_engines} malicious")
    print(f"  Country    : {enrichment.vt_country}")
    print(f"  Ports      : {enrichment.shodan_open_ports}")

    # Stage 3: Notify
    print(f"\n[3/4] Notifications (Slack + Email)...")
    notification = run_notifications(enrichment)
    print(f"  Slack : {'sent' if notification['slack'] else 'failed'}")
    print(f"  Email : {'sent' if notification['email'] else 'failed'}")

    # Stage 4: Contain
    print(f"\n[4/4] Automated containment...")
    containment = run_containment_action(enrichment)

    # Store
    store_alert(detection, enrichment, containment)

    pipeline_ms = (time.perf_counter() - start) * 1000

    print(f"\n{'='*60}")
    print(f"PIPELINE COMPLETE — {pipeline_ms:.0f}ms total")
    print(f"  Verdict     : {detection.get('verdict')}")
    print(f"  Risk score  : {enrichment.risk_score()}/100")
    print(f"  Contained   : {containment.triggered}")
    print(f"  Actions     : {containment.actions_taken}")
    print(f"{'='*60}")

    return {
        "flow_id":       flow_id,
        "verdict":       detection.get("verdict"),
        "severity":      detection.get("severity"),
        "risk_score":    enrichment.risk_score(),
        "notifications": notification,
        "containment":   containment.actions_taken,
        "pipeline_ms":   round(pipeline_ms, 2),
    }


# ── Live demo scenario ────────────────────────────────────────────────────────

def run_demo():
    """
    Full live demo scenario — required by the project spec:
    "inject malicious traffic → model fires → alert enriched →
     automated response executes"

    Runs 4 flows: 2 attacks, 1 benign, 1 borderline.
    """
    print("\n" + "="*60)
    print("SecOpsAI — LIVE DEMO")
    print("Inject traffic → detect → enrich → contain")
    print("="*60)

    demo_flows = [
        {
            "description": "C2 Beaconing — Ares botnet pattern",
            "flow_id":     "demo-c2-beacon-001",
            "source_ip":   "185.220.101.45",
            "features": {
                "flow_duration_ms":        200000.0,
                "fwd_packet_length_mean":  250.0,
                "bwd_packet_length_mean":  50.0,
                "flow_bytes_per_second":   300.0,
                "flow_packets_per_second": 140.0,
                "flow_iat_std":            10000.0,
                "flow_iat_mean":           50000.0,
                "fwd_iat_std":             8000.0,
                "packet_length_variance":  150.0,
                "down_up_ratio":           0.3,
                "active_mean":             7000.0,
            }
        },
        {
            "description": "DNS Tunnelling — iodine exfil pattern",
            "flow_id":     "demo-dns-tunnel-002",
            "source_ip":   "45.142.212.100",
            "features": {
                "flow_duration_ms":        500000.0,
                "fwd_packet_length_mean":  310.0,
                "bwd_packet_length_mean":  80.0,
                "flow_bytes_per_second":   200.0,
                "flow_packets_per_second": 20.0,
                "flow_iat_std":            50000.0,
                "flow_iat_mean":           100000.0,
                "fwd_iat_std":             40000.0,
                "packet_length_variance":  80.0,
                "down_up_ratio":           0.25,
                "active_mean":             15000.0,
            }
        },
        {
            "description": "Normal HTTPS browsing — benign",
            "flow_id":     "demo-benign-003",
            "source_ip":   "192.168.1.50",
            "features": {
                "flow_duration_ms":        1200.5,
                "fwd_packet_length_mean":  95.3,
                "bwd_packet_length_mean":  780.1,
                "flow_bytes_per_second":   7500.0,
                "flow_packets_per_second": 28.4,
                "flow_iat_std":            280000.0,
                "flow_iat_mean":           390000.0,
                "fwd_iat_std":             240000.0,
                "packet_length_variance":  1900.2,
                "down_up_ratio":           7.8,
                "active_mean":             48000.0,
            }
        },
    ]

    results = []
    for flow in demo_flows:
        print(f"\n>>> {flow['description']}")
        result = run_pipeline(
            features=flow["features"],
            flow_id=flow["flow_id"],
            source_ip=flow["source_ip"],
        )
        results.append(result)
        time.sleep(0.5)

    print("\n" + "="*60)
    print("DEMO SUMMARY")
    print("="*60)
    for r in results:
        print(f"  {r['flow_id']:<30} verdict={r.get('verdict'):<10} "
              f"risk={r.get('risk_score', 0):>3}/100  "
              f"actions={r.get('containment', [])}")

    with open("demo_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] Demo results → demo_results.json")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SecOpsAI alert pipeline")
    parser.add_argument("--demo", action="store_true", help="Run live demo scenario")
    args = parser.parse_args()

    if args.demo:
        run_demo()
    else:
        # Single test flow
        run_pipeline(
            features={
                "flow_duration_ms": 200000.0,
                "fwd_packet_length_mean": 250.0,
                "bwd_packet_length_mean": 50.0,
                "flow_bytes_per_second": 300.0,
                "flow_packets_per_second": 140.0,
                "flow_iat_std": 10000.0,
                "flow_iat_mean": 50000.0,
                "fwd_iat_std": 8000.0,
                "packet_length_variance": 150.0,
                "down_up_ratio": 0.3,
                "active_mean": 7000.0,
            },
            flow_id="test-flow-001",
            source_ip="185.220.101.45",
        )

"""
SecOpsAI — Phase 6, Part 1
Alert enrichment via VirusTotal and Shodan.

When the detection API fires an alert, this module:
  1. Extracts the source IP from the flow
  2. Queries VirusTotal for malicious reputation
  3. Queries Shodan for open ports and known services
  4. Returns enriched alert context for the response pipeline

Environment variables required:
  VIRUSTOTAL_API_KEY  — free tier at https://www.virustotal.com
  SHODAN_API_KEY      — free tier at https://account.shodan.io

Run standalone: python enrichment.py
"""

import os
import json
import time
import logging
import urllib.request
import urllib.error
from dataclasses import dataclass, field, asdict
from typing import Optional

logger = logging.getLogger("secopsai.enrichment")

VIRUSTOTAL_API_KEY = os.environ.get("VIRUSTOTAL_API_KEY", "")
SHODAN_API_KEY     = os.environ.get("SHODAN_API_KEY", "")


# ── Enrichment result container ───────────────────────────────────────────────

@dataclass
class EnrichmentResult:
    ip_address:          str
    verdict:             str
    severity:            str
    flow_id:             Optional[str]     = None

    # VirusTotal fields
    vt_malicious_count:  int               = 0
    vt_total_engines:    int               = 0
    vt_reputation:       int               = 0
    vt_country:          str               = "unknown"
    vt_as_owner:         str               = "unknown"
    vt_tags:             list              = field(default_factory=list)
    vt_queried:          bool              = False
    vt_error:            Optional[str]     = None

    # Shodan fields
    shodan_open_ports:   list              = field(default_factory=list)
    shodan_hostnames:    list              = field(default_factory=list)
    shodan_org:          str               = "unknown"
    shodan_os:           Optional[str]     = None
    shodan_queried:      bool              = False
    shodan_error:        Optional[str]     = None

    # Pipeline metadata
    enriched_at:         str               = ""
    enrichment_ms:       float             = 0.0

    def risk_score(self) -> int:
        """
        Composite risk score 0-100 combining detection severity
        and threat intelligence results.
        """
        score = 0
        if self.severity == "high":   score += 40
        elif self.severity == "medium": score += 20
        elif self.severity == "low":  score += 10

        if self.vt_total_engines > 0:
            vt_ratio = self.vt_malicious_count / self.vt_total_engines
            score += int(vt_ratio * 40)

        if self.vt_reputation < -10:
            score += 20

        if any(p in self.shodan_open_ports for p in [22, 23, 3389, 445]):
            score += 10

        return min(score, 100)

    def to_dict(self):
        d = asdict(self)
        d["risk_score"] = self.risk_score()
        return d

    def summary(self) -> str:
        return (
            f"IP: {self.ip_address} | "
            f"Verdict: {self.verdict} | "
            f"Severity: {self.severity} | "
            f"VT malicious: {self.vt_malicious_count}/{self.vt_total_engines} | "
            f"Risk score: {self.risk_score()}/100"
        )


# ── VirusTotal enrichment ─────────────────────────────────────────────────────

def enrich_virustotal(ip: str) -> dict:
    """
    Queries VirusTotal IP address report endpoint.
    Returns parsed reputation data or error dict.
    Free tier: 4 requests/minute, 500/day.
    """
    if not VIRUSTOTAL_API_KEY:
        return {"error": "VIRUSTOTAL_API_KEY not set — skipping VT enrichment"}

    url = f"https://www.virustotal.com/api/v3/ip_addresses/{ip}"
    req = urllib.request.Request(
        url,
        headers={
            "x-apikey": VIRUSTOTAL_API_KEY,
            "Accept": "application/json",
        }
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())

        attrs = data.get("data", {}).get("attributes", {})
        stats = attrs.get("last_analysis_stats", {})

        return {
            "malicious_count": stats.get("malicious", 0),
            "total_engines":   sum(stats.values()),
            "reputation":      attrs.get("reputation", 0),
            "country":         attrs.get("country", "unknown"),
            "as_owner":        attrs.get("as_owner", "unknown"),
            "tags":            attrs.get("tags", []),
            "queried":         True,
        }

    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {"queried": True, "malicious_count": 0, "total_engines": 0,
                    "reputation": 0, "country": "unknown", "as_owner": "unknown", "tags": []}
        return {"error": f"VT HTTP {e.code}: {e.reason}", "queried": False}
    except Exception as e:
        return {"error": str(e), "queried": False}


# ── Shodan enrichment ─────────────────────────────────────────────────────────

def enrich_shodan(ip: str) -> dict:
    """
    Queries Shodan host API for open ports, services, OS.
    Free API key gives limited access — no scan history.
    """
    if not SHODAN_API_KEY:
        return {"error": "SHODAN_API_KEY not set — skipping Shodan enrichment"}

    url = f"https://api.shodan.io/shodan/host/{ip}?key={SHODAN_API_KEY}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())

        return {
            "open_ports": data.get("ports", []),
            "hostnames":  data.get("hostnames", []),
            "org":        data.get("org", "unknown"),
            "os":         data.get("os"),
            "queried":    True,
        }

    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {"queried": True, "open_ports": [], "hostnames": [], "org": "unknown", "os": None}
        return {"error": f"Shodan HTTP {e.code}", "queried": False}
    except Exception as e:
        return {"error": str(e), "queried": False}


# ── Simulated enrichment (for demo / no API keys) ────────────────────────────

def enrich_simulated(ip: str, verdict: str, severity: str) -> dict:
    """
    Returns realistic simulated enrichment data.
    Used when API keys are not configured — keeps the pipeline
    fully demonstrable without live API calls.
    """
    import hashlib
    seed = int(hashlib.md5(ip.encode()).hexdigest()[:8], 16)

    if verdict == "malicious":
        return {
            "vt": {
                "malicious_count": (seed % 30) + 5,
                "total_engines":   72,
                "reputation":      -((seed % 50) + 10),
                "country":         ["RU", "CN", "KP", "IR"][seed % 4],
                "as_owner":        f"AS{seed % 65535} SIMULATED-ISP",
                "tags":            ["malware", "c2"][:(seed % 2) + 1],
                "queried":         True,
                "simulated":       True,
            },
            "shodan": {
                "open_ports": [22, 80, 443, 4444][:(seed % 3) + 1],
                "hostnames":  [f"host-{seed % 999}.malicious.example"],
                "org":        f"SIMULATED-ORG-{seed % 100}",
                "os":         ["Linux", "Windows"][seed % 2],
                "queried":    True,
                "simulated":  True,
            }
        }
    else:
        return {
            "vt":     {"malicious_count": 0, "total_engines": 72, "reputation": 0,
                       "country": "US", "as_owner": "LEGITIMATE-ISP", "tags": [],
                       "queried": True, "simulated": True},
            "shodan": {"open_ports": [80, 443], "hostnames": [],
                       "org": "LEGITIMATE-ORG", "os": None,
                       "queried": True, "simulated": True},
        }


# ── Main enrichment function ──────────────────────────────────────────────────

def enrich_alert(
    ip_address: str,
    verdict: str,
    severity: str,
    flow_id: Optional[str] = None,
) -> EnrichmentResult:
    """
    Full enrichment pipeline for a single alert.
    Tries live APIs first, falls back to simulation if keys absent.
    """
    from datetime import datetime, timezone
    start = time.perf_counter()

    result = EnrichmentResult(
        ip_address=ip_address,
        verdict=verdict,
        severity=severity,
        flow_id=flow_id,
        enriched_at=datetime.now(timezone.utc).isoformat(),
    )

    use_simulation = not VIRUSTOTAL_API_KEY and not SHODAN_API_KEY

    if use_simulation:
        logger.info(f"No API keys configured — using simulated enrichment for {ip_address}")
        sim = enrich_simulated(ip_address, verdict, severity)
        vt_data     = sim["vt"]
        shodan_data = sim["shodan"]
    else:
        vt_data     = enrich_virustotal(ip_address)
        shodan_data = enrich_shodan(ip_address)

    # Apply VT results
    result.vt_queried        = vt_data.get("queried", False)
    result.vt_error          = vt_data.get("error")
    result.vt_malicious_count = vt_data.get("malicious_count", 0)
    result.vt_total_engines   = vt_data.get("total_engines", 0)
    result.vt_reputation      = vt_data.get("reputation", 0)
    result.vt_country         = vt_data.get("country", "unknown")
    result.vt_as_owner        = vt_data.get("as_owner", "unknown")
    result.vt_tags            = vt_data.get("tags", [])

    # Apply Shodan results
    result.shodan_queried    = shodan_data.get("queried", False)
    result.shodan_error      = shodan_data.get("error")
    result.shodan_open_ports = shodan_data.get("open_ports", [])
    result.shodan_hostnames  = shodan_data.get("hostnames", [])
    result.shodan_org        = shodan_data.get("org", "unknown")
    result.shodan_os         = shodan_data.get("os")

    result.enrichment_ms = (time.perf_counter() - start) * 1000
    return result


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("=" * 55)
    print("SecOpsAI — Alert Enrichment Test")
    print("=" * 55)

    test_cases = [
        ("192.168.1.100", "malicious", "high",   "flow-c2-001"),
        ("10.0.0.55",     "malicious", "medium",  "flow-lat-002"),
        ("8.8.8.8",       "benign",    "none",    "flow-ben-003"),
    ]

    for ip, verdict, severity, flow_id in test_cases:
        print(f"\nEnriching: {ip} ({verdict})")
        result = enrich_alert(ip, verdict, severity, flow_id)
        print(f"  {result.summary()}")
        print(f"  Open ports    : {result.shodan_open_ports}")
        print(f"  VT tags       : {result.vt_tags}")
        print(f"  Country       : {result.vt_country}")
        print(f"  Enrichment ms : {result.enrichment_ms:.2f}")

    print("\n[DONE] Enrichment pipeline working")

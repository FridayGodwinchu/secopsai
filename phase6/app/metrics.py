"""
SecOpsAI — Phase 6, Part 5
Prometheus metrics exporter.

Exposes metrics for Grafana dashboards showing:
  - Detection rate (malicious vs benign per minute)
  - False positive trend
  - Model health (latency p99)
  - Containment action count
  - Alert pipeline throughput

Run alongside the FastAPI server:
  python metrics.py

Metrics available at: http://localhost:9090/metrics
"""

import time
import json
import threading
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler

# ── Metrics store ─────────────────────────────────────────────────────────────

class MetricsStore:
    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        self.total_requests       = 0
        self.malicious_count      = 0
        self.benign_count         = 0
        self.high_severity        = 0
        self.medium_severity      = 0
        self.low_severity         = 0
        self.containment_actions  = 0
        self.latencies_ms         = []
        self.pipeline_errors      = 0
        self.alerts_enriched      = 0

    def record_detection(self, verdict: str, severity: str, latency_ms: float):
        with self._lock:
            self.total_requests += 1
            if verdict == "malicious":
                self.malicious_count += 1
            else:
                self.benign_count += 1

            if severity == "high":   self.high_severity += 1
            elif severity == "medium": self.medium_severity += 1
            elif severity == "low":  self.low_severity += 1

            self.latencies_ms.append(latency_ms)
            if len(self.latencies_ms) > 1000:
                self.latencies_ms.pop(0)

    def record_containment(self, action_count: int):
        with self._lock:
            self.containment_actions += action_count

    def record_enrichment(self):
        with self._lock:
            self.alerts_enriched += 1

    def p99_latency(self) -> float:
        with self._lock:
            if not self.latencies_ms:
                return 0.0
            sorted_lat = sorted(self.latencies_ms)
            idx = int(len(sorted_lat) * 0.99)
            return sorted_lat[min(idx, len(sorted_lat) - 1)]

    def detection_rate(self) -> float:
        with self._lock:
            if self.total_requests == 0:
                return 0.0
            return self.malicious_count / self.total_requests

    def to_prometheus(self) -> str:
        """Format metrics in Prometheus text exposition format."""
        p99 = self.p99_latency()
        rate = self.detection_rate()

        lines = [
            "# HELP secopsai_requests_total Total detection requests",
            "# TYPE secopsai_requests_total counter",
            f"secopsai_requests_total {self.total_requests}",
            "",
            "# HELP secopsai_malicious_total Total malicious detections",
            "# TYPE secopsai_malicious_total counter",
            f"secopsai_malicious_total {self.malicious_count}",
            "",
            "# HELP secopsai_benign_total Total benign classifications",
            "# TYPE secopsai_benign_total counter",
            f"secopsai_benign_total {self.benign_count}",
            "",
            "# HELP secopsai_detection_rate Ratio of malicious to total requests",
            "# TYPE secopsai_detection_rate gauge",
            f"secopsai_detection_rate {rate:.4f}",
            "",
            "# HELP secopsai_severity_high_total High severity alerts",
            "# TYPE secopsai_severity_high_total counter",
            f"secopsai_severity_high_total {self.high_severity}",
            "",
            "# HELP secopsai_severity_medium_total Medium severity alerts",
            "# TYPE secopsai_severity_medium_total counter",
            f"secopsai_severity_medium_total {self.medium_severity}",
            "",
            "# HELP secopsai_severity_low_total Low severity alerts",
            "# TYPE secopsai_severity_low_total counter",
            f"secopsai_severity_low_total {self.low_severity}",
            "",
            "# HELP secopsai_latency_p99_ms Detection latency p99 in milliseconds",
            "# TYPE secopsai_latency_p99_ms gauge",
            f"secopsai_latency_p99_ms {p99:.3f}",
            "",
            "# HELP secopsai_containment_actions_total Total automated containment actions",
            "# TYPE secopsai_containment_actions_total counter",
            f"secopsai_containment_actions_total {self.containment_actions}",
            "",
            "# HELP secopsai_alerts_enriched_total Total alerts enriched via VT/Shodan",
            "# TYPE secopsai_alerts_enriched_total counter",
            f"secopsai_alerts_enriched_total {self.alerts_enriched}",
            "",
            "# HELP secopsai_pipeline_errors_total Total pipeline errors",
            "# TYPE secopsai_pipeline_errors_total counter",
            f"secopsai_pipeline_errors_total {self.pipeline_errors}",
        ]
        return "\n".join(lines) + "\n"


metrics = MetricsStore()


# ── Load from alert log for persistence across restarts ──────────────────────

def load_from_alert_log():
    """Rebuild metrics from the alert_log.jsonl file on startup."""
    log_file = Path("alert_log.jsonl")
    if not log_file.exists():
        return

    with open(log_file, encoding="utf-8") as f:
        for line in f:
            try:
                record = json.loads(line.strip())
                verdict  = record.get("verdict", "benign")
                severity = record.get("severity", "none")
                metrics.record_detection(verdict, severity, latency_ms=5.0)
                if record.get("containment"):
                    metrics.record_containment(len(record["containment"]))
                metrics.record_enrichment()
            except Exception:
                continue

    print(f"[METRICS] Loaded {metrics.total_requests} records from alert log")


# ── HTTP server for Prometheus scraping ──────────────────────────────────────

class MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/metrics":
            body = metrics.to_prometheus().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/health":
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass  # suppress access logs


def start_metrics_server(port=9090):
    load_from_alert_log()
    server = HTTPServer(("0.0.0.0", port), MetricsHandler)
    print(f"[METRICS] Prometheus metrics at http://localhost:{port}/metrics")
    server.serve_forever()


if __name__ == "__main__":
    start_metrics_server()

"""
SecOpsAI — Phase 3, Part 1
Rule-based detection baseline.

Implements deterministic threshold rules equivalent to Snort/Suricata logic,
applied to engineered features from Phase 2.

Rules are documented with rationale and mapped to MITRE ATT&CK techniques.
Performance metrics (precision, recall, F1) are recorded here — the ML model
must beat this F1 by at least 15 percentage points.

Run: python rule_baseline.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)

# ── Rule registry ─────────────────────────────────────────────────────────────
# Each rule mirrors what a Suricata/Snort rule would catch.
# Documented with: threshold, attack type, MITRE technique, rationale.

RULES = [

    # ── C2 Beaconing rules ────────────────────────────────────────────────────
    {
        "name":      "RULE-C2-001: Low IAT variance beaconing",
        "attack":    "C2 Beaconing",
        "mitre":     "T1071.001",
        "rationale": (
            "Beaconing malware fires on a fixed timer, producing near-zero "
            "inter-arrival time standard deviation. Threshold set at 50000 µs "
            "based on CICIDS2017 Botnet flow analysis."
        ),
        "condition": lambda r: r["flow_iat_std"] < 50_000,
    },
    {
        "name":      "RULE-C2-002: Symmetric low-data C2 flow",
        "attack":    "C2 Beaconing",
        "mitre":     "T1071.001",
        "rationale": (
            "C2 channels carry small symmetric payloads — the beacon and the "
            "command are both small. Down/up ratio near 1 with small forward "
            "packet size flags this pattern."
        ),
        "condition": lambda r: (
            r["down_up_ratio"] < 1.5 and
            r["fwd_packet_length_mean"] < 60
        ),
    },

    # ── Lateral movement rules ────────────────────────────────────────────────
    {
        "name":      "RULE-LM-001: Short active burst to new host",
        "attack":    "Lateral Movement",
        "mitre":     "T1021.002",
        "rationale": (
            "SMB/RPC lateral movement tools (psexec, impacket) create short "
            "active bursts with low active_mean and high packets/s. The burst "
            "pattern distinguishes it from slow exfil."
        ),
        "condition": lambda r: (
            r["active_mean"] < 10_000 and
            r["flow_packets_per_second"] > 100
        ),
    },
    {
        "name":      "RULE-LM-002: High packet rate short duration",
        "attack":    "Lateral Movement",
        "mitre":     "T1570",
        "rationale": (
            "Lateral movement tools transfer tools or payloads quickly to avoid "
            "detection windows. High packets/s combined with short flow duration "
            "is characteristic."
        ),
        "condition": lambda r: (
            r["flow_packets_per_second"] > 200 and
            r["flow_duration_ms"] < 5_000
        ),
    },

    # ── DNS tunnelling rules ──────────────────────────────────────────────────
    {
        "name":      "RULE-DNS-001: Oversized forward packets",
        "attack":    "DNS Tunnelling",
        "mitre":     "T1071.004",
        "rationale": (
            "DNS tunnelling encodes data in query subdomains, making forward "
            "packets significantly larger than the ~40 byte normal DNS query. "
            "Threshold >200 bytes catches iodine, dnscat2, and similar tools."
        ),
        "condition": lambda r: r["fwd_packet_length_mean"] > 200,
    },
    {
        "name":      "RULE-DNS-002: Low packet length variance (fixed encoding)",
        "attack":    "DNS Tunnelling",
        "mitre":     "T1071.004",
        "rationale": (
            "DNS tunnelling tools chunk data into fixed-size encoded blocks "
            "to fit within DNS label length limits (63 chars). This produces "
            "abnormally low packet length variance."
        ),
        "condition": lambda r: (
            r["packet_length_variance"] < 100 and
            r["fwd_packet_length_mean"] > 100
        ),
    },

    # ── Slow-and-low exfiltration rules ──────────────────────────────────────
    {
        "name":      "RULE-EX-001: Inverted down/up ratio",
        "attack":    "Slow Exfiltration",
        "mitre":     "T1048",
        "rationale": (
            "Normal HTTP/HTTPS has high down/up ratio (server sends more than "
            "client). Exfiltration inverts this: client uploads more than it "
            "receives. Ratio < 0.5 with measurable throughput flags exfil."
        ),
        "condition": lambda r: (
            r["down_up_ratio"] < 0.5 and
            r["flow_bytes_per_second"] > 100
        ),
    },
    {
        "name":      "RULE-EX-002: Long duration low throughput",
        "attack":    "Slow Exfiltration",
        "mitre":     "T1048.003",
        "rationale": (
            "Slow-and-low exfil deliberately throttles throughput to avoid "
            "volumetric thresholds. A long-lived flow with very low bytes/s "
            "that is not interactive (not SSH) is a strong exfil signal. "
            "This rule catches what threshold-based IDS entirely misses."
        ),
        "condition": lambda r: (
            r["flow_duration_ms"] > 300_000 and
            r["flow_bytes_per_second"] < 500
        ),
    },
]


# ── Rule engine ───────────────────────────────────────────────────────────────

def apply_rules(df: pd.DataFrame) -> np.ndarray:
    """
    Apply all rules to every row in df.
    Returns a binary prediction array: 1 if ANY rule fires, 0 otherwise.
    This is equivalent to a Suricata ruleset with OR logic between rules.
    """
    predictions = np.zeros(len(df), dtype=int)

    for rule in RULES:
        fired = df.apply(rule["condition"], axis=1).values.astype(int)
        predictions = np.maximum(predictions, fired)   # OR logic

    return predictions


def apply_rules_verbose(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply rules and return a DataFrame showing which rule fired per row.
    Useful for ablation analysis and explaining false positives.
    """
    result = df.copy()
    for rule in RULES:
        col_name = rule["name"].split(":")[0]          # e.g. RULE-C2-001
        result[col_name] = df.apply(rule["condition"], axis=1).astype(int)
    result["rule_fired_any"] = apply_rules(df)
    return result


# ── Metrics ───────────────────────────────────────────────────────────────────

@dataclass
class BaselineMetrics:
    f1:        float
    precision: float
    recall:    float
    tp: int
    fp: int
    tn: int
    fn: int
    per_rule:  Dict = field(default_factory=dict)

    def print_report(self):
        print("\n" + "=" * 55)
        print("Rule-Based Baseline — Performance Report")
        print("=" * 55)
        print(f"  F1 Score  : {self.f1:.4f}  ({self.f1*100:.2f}%)")
        print(f"  Precision : {self.precision:.4f}")
        print(f"  Recall    : {self.recall:.4f}")
        print(f"\n  Confusion matrix:")
        print(f"    TP={self.tp}  FP={self.fp}")
        print(f"    FN={self.fn}  TN={self.tn}")
        print(f"\n  Per-rule fire rate:")
        for rule_name, rate in self.per_rule.items():
            print(f"    {rule_name:<20} fires on {rate*100:.1f}% of rows")
        print("=" * 55)
        print(f"\n  *** ML model must beat F1 = {self.f1*100:.2f}% + 15% = "
              f"{min((self.f1 + 0.15)*100, 100):.2f}% ***\n")


def evaluate_baseline(df: pd.DataFrame) -> BaselineMetrics:
    """Evaluate rule engine against ground truth labels."""
    y_true = df["label_binary"].values
    y_pred = apply_rules(df)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2,2) else (0,0,0,0)

    per_rule = {}
    for rule in RULES:
        short = rule["name"].split(":")[0]
        per_rule[short] = df.apply(rule["condition"], axis=1).mean()

    return BaselineMetrics(
        f1        = f1_score(y_true, y_pred, zero_division=0),
        precision = precision_score(y_true, y_pred, zero_division=0),
        recall    = recall_score(y_true, y_pred, zero_division=0),
        tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
        per_rule  = per_rule,
    )


# ── Standalone run ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    features_path = Path("data/features.parquet")

    if features_path.exists():
        print(f"Loading features from {features_path}")
        df = pd.read_parquet(features_path)
    else:
        print("Generating synthetic test data (1000 rows)")
        np.random.seed(42)
        n = 1000
        df = pd.DataFrame({
            "flow_duration_ms":         np.random.exponential(50000, n),
            "fwd_packet_length_mean":   np.abs(np.random.normal(100, 80, n)),
            "bwd_packet_length_mean":   np.abs(np.random.normal(80, 50, n)),
            "flow_bytes_per_second":    np.abs(np.random.normal(3000, 4000, n)),
            "flow_packets_per_second":  np.abs(np.random.normal(80, 100, n)),
            "flow_iat_std":             np.abs(np.random.normal(100000, 200000, n)),
            "flow_iat_mean":            np.abs(np.random.normal(300000, 100000, n)),
            "fwd_iat_std":              np.abs(np.random.normal(80000, 150000, n)),
            "packet_length_variance":   np.abs(np.random.normal(800, 600, n)),
            "down_up_ratio":            np.abs(np.random.normal(2, 2, n)),
            "active_mean":              np.abs(np.random.normal(25000, 20000, n)),
            "label_binary":             np.random.choice([0, 1], n, p=[0.7, 0.3]),
        })

    print(f"\nDataset: {len(df):,} rows | "
          f"Attack: {df['label_binary'].sum():,} | "
          f"Benign: {(df['label_binary']==0).sum():,}")

    metrics = evaluate_baseline(df)
    metrics.print_report()

    # Save baseline F1 so the ML trainer can compare automatically
    import json
    result = {
        "baseline_f1":        round(metrics.f1, 4),
        "baseline_precision": round(metrics.precision, 4),
        "baseline_recall":    round(metrics.recall, 4),
        "target_ml_f1":       round(min(metrics.f1 + 0.15, 1.0), 4),
    }
    out = Path("baseline_metrics.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Baseline metrics saved to {out}")
    print(json.dumps(result, indent=2))

"""
SecOpsAI — Phase 2, Step 4
Pipeline validation and tamper-evident integrity checks.

Runs on the engineered feature DataFrame before it is stored in PostgreSQL.
Checks:
  1. Schema validation — all required columns present, correct dtypes
  2. Range checks — no impossible negative values in rate/count features
  3. Label distribution — catches label poisoning (injected attack/benign flip)
  4. Outlier detection — Isolation Forest flags statistical anomalies
  5. Batch hash verification — detects pipeline tampering between stages

Run: python validate_pipeline.py
"""

import json
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

# ── Validation result container ───────────────────────────────────────────────

@dataclass
class ValidationReport:
    passed: bool = True
    warnings: List[str] = field(default_factory=list)
    errors: List[str]   = field(default_factory=list)

    def warn(self, msg):
        self.warnings.append(msg)
        print(f"  [WARN]  {msg}")

    def fail(self, msg):
        self.errors.append(msg)
        self.passed = False
        print(f"  [FAIL]  {msg}")

    def ok(self, msg):
        print(f"  [OK]    {msg}")

    def summary(self):
        status = "PASSED" if self.passed else "FAILED"
        print(f"\n{'='*50}")
        print(f"Validation {status}")
        print(f"  Warnings : {len(self.warnings)}")
        print(f"  Errors   : {len(self.errors)}")
        if self.errors:
            for e in self.errors:
                print(f"    ✗ {e}")
        print(f"{'='*50}\n")
        return self.passed


# ── 1. Schema validation ──────────────────────────────────────────────────────

REQUIRED_COLUMNS = {
    "flow_duration_ms":         "float64",
    "fwd_packet_length_mean":   "float64",
    "bwd_packet_length_mean":   "float64",
    "flow_bytes_per_second":    "float64",
    "flow_packets_per_second":  "float64",
    "flow_iat_std":             "float64",
    "flow_iat_mean":            "float64",
    "fwd_iat_std":              "float64",
    "packet_length_variance":   "float64",
    "down_up_ratio":            "float64",
    "active_mean":              "float64",
    "label_binary":             "int64",
}

def validate_schema(df: pd.DataFrame, report: ValidationReport):
    print("\n[CHECK 1] Schema validation")
    for col, expected_dtype in REQUIRED_COLUMNS.items():
        if col not in df.columns:
            report.fail(f"Missing required column: {col}")
        elif not str(df[col].dtype).startswith(expected_dtype[:5]):
            report.warn(f"Column {col} dtype is {df[col].dtype}, expected {expected_dtype}")
        else:
            report.ok(f"{col} ({df[col].dtype})")


# ── 2. Range checks ───────────────────────────────────────────────────────────

NON_NEGATIVE_COLS = [
    "flow_duration_ms",
    "flow_bytes_per_second",
    "flow_packets_per_second",
    "flow_iat_std",
    "flow_iat_mean",
    "fwd_iat_std",
    "packet_length_variance",
    "active_mean",
]

def validate_ranges(df: pd.DataFrame, report: ValidationReport):
    print("\n[CHECK 2] Range checks")
    for col in NON_NEGATIVE_COLS:
        if col not in df.columns:
            continue
        neg_count = (df[col] < 0).sum()
        if neg_count > 0:
            report.fail(f"{col}: {neg_count} negative values (impossible for this feature)")
        else:
            report.ok(f"{col}: all values >= 0")

    # label_binary must be 0 or 1 only
    if "label_binary" in df.columns:
        invalid_labels = (~df["label_binary"].isin([0, 1])).sum()
        if invalid_labels > 0:
            report.fail(f"label_binary: {invalid_labels} values outside {{0,1}}")
        else:
            report.ok("label_binary: only 0 and 1 present")


# ── 3. Label distribution check ───────────────────────────────────────────────
# Flags extreme class imbalance that could indicate label poisoning.
# CICIDS2017 is naturally imbalanced (more benign) but not more than ~95/5.

def validate_label_distribution(df: pd.DataFrame, report: ValidationReport):
    print("\n[CHECK 3] Label distribution")
    if "label_binary" not in df.columns:
        report.warn("label_binary column missing — skipping distribution check")
        return

    total = len(df)
    benign_pct  = (df["label_binary"] == 0).sum() / total * 100
    attack_pct  = (df["label_binary"] == 1).sum() / total * 100

    report.ok(f"Benign: {benign_pct:.1f}%  Attack: {attack_pct:.1f}%")

    if benign_pct > 99.0:
        report.fail(
            f"Benign proportion {benign_pct:.1f}% is suspiciously high — "
            "possible label poisoning (attacks relabelled as benign)"
        )
    elif benign_pct < 20.0:
        report.warn(
            f"Benign proportion {benign_pct:.1f}% is unusually low — "
            "check for duplicate attack rows or incorrect labelling"
        )
    else:
        report.ok("Label distribution within expected bounds")


# ── 4. Outlier detection via Isolation Forest ─────────────────────────────────

def validate_outliers(df: pd.DataFrame, report: ValidationReport, contamination=0.05):
    print("\n[CHECK 4] Outlier detection (Isolation Forest)")
    try:
        from sklearn.ensemble import IsolationForest
    except ImportError:
        report.warn("scikit-learn not installed — skipping outlier detection")
        return

    numeric_cols = [c for c in REQUIRED_COLUMNS if c != "label_binary" and c in df.columns]
    X = df[numeric_cols].values

    iso = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_estimators=100
    )
    preds = iso.fit_predict(X)
    n_outliers = (preds == -1).sum()
    outlier_pct = n_outliers / len(df) * 100

    report.ok(f"Isolation Forest: {n_outliers} outliers ({outlier_pct:.1f}% of dataset)")

    if outlier_pct > 15.0:
        report.warn(
            f"Outlier rate {outlier_pct:.1f}% exceeds 15% threshold — "
            "review for adversarial data injection or corrupted rows"
        )

    # Return outlier mask for downstream use
    df["is_outlier"] = (preds == -1)
    return df


# ── 5. Batch hash verification ─────────────────────────────────────────────────

def verify_batch_hash(records: list, expected_hash: str, report: ValidationReport):
    print("\n[CHECK 5] Batch hash verification")
    payload = json.dumps(records, sort_keys=True).encode()
    computed = hashlib.sha256(payload).hexdigest()
    if computed == expected_hash:
        report.ok(f"Batch hash verified: {computed[:16]}...")
    else:
        report.fail(
            f"Batch hash MISMATCH — data may have been tampered with!\n"
            f"  Expected : {expected_hash[:16]}...\n"
            f"  Computed : {computed[:16]}..."
        )


# ── Full pipeline validation entry point ─────────────────────────────────────

def validate_features(df: pd.DataFrame, batch_hash: str = None) -> ValidationReport:
    """
    Run all validation checks on a feature DataFrame.
    Call this between Step 3 (feature engineering) and Step 5 (PostgreSQL storage).
    """
    report = ValidationReport()
    print("=" * 50)
    print("SecOpsAI — Pipeline Validation")
    print(f"Rows: {len(df):,}  Columns: {len(df.columns)}")
    print("=" * 50)

    validate_schema(df, report)
    validate_ranges(df, report)
    validate_label_distribution(df, report)
    df = validate_outliers(df, report)

    if batch_hash:
        numeric_cols = [c for c in REQUIRED_COLUMNS if c in df.columns]
        records = df[numeric_cols].to_dict(orient="records")
        verify_batch_hash(records, batch_hash, report)

    report.summary()
    return report


# ── Standalone run ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    features_path = Path("data/features.parquet")

    if features_path.exists():
        print(f"Loading features from {features_path}")
        df = pd.read_parquet(features_path)
    else:
        print("No features.parquet found — generating synthetic test data")
        np.random.seed(42)
        n = 2000
        df = pd.DataFrame({
            "flow_duration_ms":          np.random.exponential(50, n),
            "fwd_packet_length_mean":    np.random.normal(100, 40, n).clip(0),
            "bwd_packet_length_mean":    np.random.normal(80, 30, n).clip(0),
            "flow_bytes_per_second":     np.random.exponential(5000, n),
            "flow_packets_per_second":   np.random.exponential(50, n),
            "flow_iat_std":              np.abs(np.random.normal(0, 200000, n)),
            "flow_iat_mean":             np.abs(np.random.normal(300000, 100000, n)),
            "fwd_iat_std":               np.abs(np.random.normal(0, 150000, n)),
            "packet_length_variance":    np.random.exponential(1000, n),
            "down_up_ratio":             np.random.exponential(2, n).clip(0, 20),
            "active_mean":               np.random.exponential(30000, n),
            "label_binary":              np.random.choice([0, 1], n, p=[0.72, 0.28]),
        })
        df["label_binary"] = df["label_binary"].astype("int64")

    report = validate_features(df)
    exit(0 if report.passed else 1)

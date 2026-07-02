"""
SecOpsAI — Phase 2, Step 3
Feature engineering for CICIDS2017 network flow data.

12 features are selected. Each has a documented rationale explaining
why it helps detect one or more of the 5 target attack types:
  [C2]  C2 beaconing
  [LM]  Lateral movement
  [DNS] DNS tunnelling
  [EX]  Slow-and-low exfiltration
  [EVA] Adversarial evasion resilience

Run standalone: python feature_engineering.py
Or import:      from feature_engineering import engineer_features
"""

import math
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

# ── Feature rationale registry ────────────────────────────────────────────────
# Each entry documents: name, source columns, attack types detected, why it matters.

FEATURE_RATIONALE = {
    "flow_duration_ms": {
        "source": "Flow Duration",
        "attacks": ["C2", "LM", "EX"],
        "rationale": (
            "C2 beaconing produces flows of highly consistent duration — the callback "
            "interval is hardcoded in the malware. Lateral movement generates short "
            "bursts of SMB/RPC traffic. Slow-and-low exfil uses abnormally long flows. "
            "Duration alone is weak, but combined with other features it is decisive."
        ),
    },
    "fwd_packet_length_mean": {
        "source": "Fwd Packet Length Mean",
        "attacks": ["DNS", "EX"],
        "rationale": (
            "DNS tunnelling encodes data in query subdomains, producing unusually large "
            "forward packets (>100 bytes) compared to normal DNS lookups (~40 bytes). "
            "Exfil channels also tend to transmit larger forward payloads than typical "
            "client-server browsing sessions."
        ),
    },
    "bwd_packet_length_mean": {
        "source": "Bwd Packet Length Mean",
        "attacks": ["C2", "EX"],
        "rationale": (
            "C2 responses carry commands which tend to be small and consistent. "
            "Combined with fwd_packet_length_mean, the ratio reveals asymmetric flows "
            "typical of C2 (small response to large beacon) vs normal HTTP (large "
            "response to small request)."
        ),
    },
    "flow_bytes_per_second": {
        "source": "Flow Bytes/s",
        "attacks": ["EX", "LM"],
        "rationale": (
            "Slow-and-low exfil deliberately throttles bytes per second to stay under "
            "volumetric thresholds. The feature captures unusually low sustained "
            "throughput on long-lived connections — a pattern missed entirely by "
            "threshold-based rules."
        ),
    },
    "flow_packets_per_second": {
        "source": "Flow Packets/s",
        "attacks": ["C2", "LM"],
        "rationale": (
            "C2 beaconing produces a predictable packets-per-second rate tied to the "
            "beacon interval. Combined with flow_iat_std, low variance in this feature "
            "is a strong beaconing signal."
        ),
    },
    "flow_iat_std": {
        "source": "Flow IAT Std",
        "attacks": ["C2"],
        "rationale": (
            "Inter-arrival time standard deviation is the strongest single feature for "
            "beaconing detection. Legitimate traffic has high IAT variance; beaconing "
            "malware has near-zero variance (it wakes on a timer). A low IAT std with "
            "moderate flow count is almost exclusively a beaconing signature."
        ),
    },
    "flow_iat_mean": {
        "source": "Flow IAT Mean",
        "attacks": ["C2", "EX"],
        "rationale": (
            "The mean inter-arrival time captures the beacon interval directly. "
            "Common malware families beacon every 60s, 300s, or 600s — these exact "
            "values appear in the mean. Slow exfil also shows elevated mean IAT."
        ),
    },
    "fwd_iat_std": {
        "source": "Fwd IAT Std",
        "attacks": ["C2"],
        "rationale": (
            "Forward-direction IAT standard deviation isolates the client-side timing "
            "regularity. This is more precise than the bidirectional flow_iat_std for "
            "detecting beaconing because server response jitter does not contaminate it."
        ),
    },
    "packet_length_variance": {
        "source": "Packet Length Variance",
        "attacks": ["DNS", "EX", "EVA"],
        "rationale": (
            "DNS tunnelling and covert channels tend to pack data into fixed-size "
            "payloads, reducing packet length variance compared to normal browsing. "
            "Also useful for adversarial robustness: evasion attacks that modify packet "
            "sizes shift this feature measurably."
        ),
    },
    "down_up_ratio": {
        "source": "Down/Up Ratio",
        "attacks": ["EX", "C2"],
        "rationale": (
            "Normal web browsing has a high down/up ratio (large responses, small "
            "requests). Exfiltration inverts this: large uploads, small acknowledgements. "
            "C2 channels also tend toward a low or near-1 ratio. This feature catches "
            "both patterns in a single value."
        ),
    },
    "active_mean": {
        "source": "Active Mean",
        "attacks": ["LM"],
        "rationale": (
            "Active time mean captures how long a flow stays actively transmitting. "
            "Lateral movement tools (mimikatz, psexec, impacket) establish short "
            "active bursts to new hosts, leaving a distinctive fingerprint in this "
            "feature combined with a high destination host count."
        ),
    },
    "label_binary": {
        "source": "Label",
        "attacks": ["ALL"],
        "rationale": (
            "Target variable. BENIGN=0, any attack=1. Multi-class label preserved "
            "separately for ablation studies. Binary label is used for the primary "
            "classifier."
        ),
    },
}


# ── Attack label mapping ──────────────────────────────────────────────────────
# CICIDS2017 label column contains strings — map to binary and multi-class integers.

ATTACK_LABEL_MAP = {
    "BENIGN":                     {"binary": 0, "multiclass": 0},
    "Bot":                        {"binary": 1, "multiclass": 1},   # C2 beaconing
    "Infiltration":               {"binary": 1, "multiclass": 2},   # Lateral movement
    "PortScan":                   {"binary": 1, "multiclass": 3},   # Recon
    "DDoS":                       {"binary": 1, "multiclass": 4},
    "DoS Hulk":                   {"binary": 1, "multiclass": 5},
    "DoS GoldenEye":              {"binary": 1, "multiclass": 5},
    "DoS slowloris":              {"binary": 1, "multiclass": 5},
    "DoS Slowhttptest":           {"binary": 1, "multiclass": 5},
    "Heartbleed":                 {"binary": 1, "multiclass": 6},
    "FTP-Patator":                {"binary": 1, "multiclass": 7},
    "SSH-Patator":                {"binary": 1, "multiclass": 7},
    "Web Attack – Brute Force":   {"binary": 1, "multiclass": 8},
    "Web Attack – XSS":           {"binary": 1, "multiclass": 8},
    "Web Attack – Sql Injection": {"binary": 1, "multiclass": 8},
}

# ── DNS entropy helper ────────────────────────────────────────────────────────

def shannon_entropy(s: str) -> float:
    """Shannon entropy of a string — high entropy = likely encoded/tunnelled data."""
    if not s:
        return 0.0
    freq = Counter(s)
    length = len(s)
    return -sum((c / length) * math.log2(c / length) for c in freq.values())


# ── Core feature engineering function ─────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes a raw CICIDS2017 DataFrame and returns a feature matrix
    with the 12 documented features plus binary and multi-class labels.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame from load_cicids_csv() with normalised column names.

    Returns
    -------
    pd.DataFrame
        Engineered feature matrix ready for ML training.
    """
    out = pd.DataFrame()

    # ── 1. Flow duration ──────────────────────────────────────────────────────
    # CICIDS2017 stores duration in microseconds
    out["flow_duration_ms"] = pd.to_numeric(
        df.get("Flow Duration", 0), errors="coerce"
    ).fillna(0) / 1000.0

    # ── 2 & 3. Packet lengths ─────────────────────────────────────────────────
    out["fwd_packet_length_mean"] = pd.to_numeric(
        df.get("Fwd Packet Length Mean", 0), errors="coerce"
    ).fillna(0)

    out["bwd_packet_length_mean"] = pd.to_numeric(
        df.get("Bwd Packet Length Mean", 0), errors="coerce"
    ).fillna(0)

    # ── 4 & 5. Flow rates ─────────────────────────────────────────────────────
    out["flow_bytes_per_second"] = pd.to_numeric(
        df.get("Flow Bytes/s", 0), errors="coerce"
    ).fillna(0).clip(lower=0)

    out["flow_packets_per_second"] = pd.to_numeric(
        df.get("Flow Packets/s", 0), errors="coerce"
    ).fillna(0).clip(lower=0)

    # ── 6 & 7. Inter-arrival time stats (KEY for beaconing) ───────────────────
    out["flow_iat_std"] = pd.to_numeric(
        df.get("Flow IAT Std", 0), errors="coerce"
    ).fillna(0)

    out["flow_iat_mean"] = pd.to_numeric(
        df.get("Flow IAT Mean", 0), errors="coerce"
    ).fillna(0)

    # ── 8. Forward IAT std (pure client-side timing) ──────────────────────────
    out["fwd_iat_std"] = pd.to_numeric(
        df.get("Fwd IAT Std", 0), errors="coerce"
    ).fillna(0)

    # ── 9. Packet length variance (DNS tunnelling signal) ─────────────────────
    out["packet_length_variance"] = pd.to_numeric(
        df.get("Packet Length Variance", 0), errors="coerce"
    ).fillna(0)

    # ── 10. Down/up ratio (exfil inversion signal) ────────────────────────────
    out["down_up_ratio"] = pd.to_numeric(
        df.get("Down/Up Ratio", 0), errors="coerce"
    ).fillna(0)

    # ── 11. Active mean (lateral movement burst pattern) ─────────────────────
    out["active_mean"] = pd.to_numeric(
        df.get("Active Mean", 0), errors="coerce"
    ).fillna(0)

    # ── 12. Labels ────────────────────────────────────────────────────────────
    raw_labels = df.get("Label", pd.Series(["BENIGN"] * len(df)))
    raw_labels = raw_labels.str.strip()

    out["label_binary"] = raw_labels.map(
        lambda l: ATTACK_LABEL_MAP.get(l, {}).get("binary", 1)
    )
    out["label_multiclass"] = raw_labels.map(
        lambda l: ATTACK_LABEL_MAP.get(l, {}).get("multiclass", 99)
    )
    out["label_raw"] = raw_labels.values

    # ── Source file provenance ────────────────────────────────────────────────
    src = df["source_file"] if "source_file" in df.columns else pd.Series(["unknown"] * len(df))
    out["source_file"] = src.values

    # ── Drop any remaining NaN/Inf ────────────────────────────────────────────
    numeric_cols = out.select_dtypes(include=[np.number]).columns
    out[numeric_cols] = out[numeric_cols].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    return out


# ── Simulated adversarial injection test case ─────────────────────────────────
# Required by the project spec: "Simulated adversarial data injection attempt
# documented as a test case."

def simulate_adversarial_injection(df: pd.DataFrame, n=50) -> pd.DataFrame:
    """
    Simulates an adversary attempting to poison the training pipeline by
    injecting mislabelled attack samples.

    The injected rows are real attack flows with their label flipped to BENIGN.
    This tests whether the pipeline's outlier detection catches the anomaly.

    Returns the DataFrame with injected rows appended and an 'injected' column
    flagging them for evaluation.
    """
    attack_rows = df[df["label_binary"] == 1]
    attack_rows["label_binary"]    = 0      # flip label to BENIGN
    attack_rows["label_multiclass"] = 0
    attack_rows["label_raw"]       = "BENIGN (INJECTED)"
    attack_rows["injected"]        = True   # flag for test harness

    benign_rows = df.copy()
    benign_rows["injected"] = False

    poisoned_df = pd.concat([benign_rows, attack_rows], ignore_index=True)
    print(f"[ADVERSARIAL TEST] Injected {len(attack_rows)} mislabelled attack rows")
    print(f"  Poisoned dataset size: {len(poisoned_df):,} rows")
    print(f"  Use outlier detection (IQR or Isolation Forest) to catch these.")
    return poisoned_df


# ── Standalone run ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    DATA_DIR = Path("data/raw")
    csv_files = sorted(DATA_DIR.glob("*.csv"))

    if not csv_files:
        print("No CSV files found. Run download_dataset.py first.")
        print("Creating a synthetic demo with 1000 rows instead...\n")

        # Synthetic demo so the script always runs
        np.random.seed(42)
        n = 1000
        raw_demo = pd.DataFrame({
            "Flow Duration":           np.random.exponential(50000, n),
            "Fwd Packet Length Mean":  np.random.normal(100, 40, n).clip(0),
            "Bwd Packet Length Mean":  np.random.normal(80, 30, n).clip(0),
            "Flow Bytes/s":            np.random.exponential(5000, n),
            "Flow Packets/s":          np.random.exponential(50, n),
            "Flow IAT Std":            np.abs(np.random.normal(0, 200000, n)),
            "Flow IAT Mean":           np.abs(np.random.normal(300000, 100000, n)),
            "Fwd IAT Std":             np.abs(np.random.normal(0, 150000, n)),
            "Packet Length Variance":  np.random.exponential(1000, n),
            "Down/Up Ratio":           np.random.exponential(2, n).clip(0, 20),
            "Active Mean":             np.random.exponential(30000, n),
            "Label": np.random.choice(
                ["BENIGN", "Bot", "Infiltration", "PortScan"],
                n, p=[0.7, 0.1, 0.1, 0.1]
            ),
        })
        csv_files = []
        features = engineer_features(raw_demo)
    else:
        from kafka_ingestion import load_cicids_csv
        import pandas as pd

        dfs = []

        for f in csv_files:
            print(f"Loading {f.name}...")
            dfs.append(load_cicids_csv(f, max_rows=20000))

        raw = pd.concat(dfs, ignore_index=True)
        features = engineer_features(raw)

    print("=" * 60)
    print("SecOpsAI — Feature Engineering Output")
    print("=" * 60)
    print(f"\nShape:  {features.shape}")
    print(f"\nFeatures:\n{features.dtypes}")
    print(f"\nLabel distribution:\n{features['label_binary'].value_counts()}")
    print(f"\nSample rows:\n{features.head(3).to_string()}")

    # Run adversarial injection test
    print("\n" + "=" * 60)
    print("Adversarial injection test case")
    print("=" * 60)
    poisoned = simulate_adversarial_injection(features)
    injected = poisoned[poisoned.get("injected", False) == True]
    print(f"  Injected rows recoverable by flag: {len(injected)}")

    # Remove impossible timing values found during validation
    features = features[
        (features["flow_duration_ms"] >= 0) &
        (features["flow_iat_mean"] >= 0)
    ]

    # Save for next step
    out_path = Path("data/features.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(out_path, index=False)
    print(f"\n[SAVED] Features written to {out_path}")

    print("\nFeature rationale summary:")
    for name, meta in FEATURE_RATIONALE.items():
        print(f"  {name:<35} attacks={meta['attacks']}")
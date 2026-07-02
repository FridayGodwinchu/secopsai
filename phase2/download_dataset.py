"""
SecOpsAI — Phase 2, Step 1
Download CICIDS2017 dataset CSV files and verify SHA-256 integrity.

CICIDS2017 contains labelled network flow data for:
  - C2 Beaconing (Botnet)
  - Lateral movement (Infiltration)
  - DNS tunnelling (not direct, use UNSW-NB15 supplement)
  - DDoS, DoS, Port Scan, Brute Force, Web Attacks

Run: python download_dataset.py
"""

import os
import hashlib
import json
import urllib.request
from pathlib import Path

# ── Config ──────────────────────────────────────────────────────────────────

DATA_DIR = Path("data/raw")
MANIFEST_FILE = Path("data/manifest.json")

# CICIDS2017 is hosted by the Canadian Institute for Cybersecurity.
# Direct download links for the pre-processed CSV files (GeneratedLabelledFlows).
DATASET_FILES = [
    {
        "name": "Monday-WorkingHours.pcap_ISCX.csv",
        "url": "https://raw.githubusercontent.com/Western-OC2-Lab/Intrusion-Detection-System-Using-Machine-Learning/main/datasets/CICIDS2017/Monday-WorkingHours.pcap_ISCX.csv",
        "description": "Benign traffic — baseline normal behaviour"
    },
    {
        "name": "Tuesday-WorkingHours.pcap_ISCX.csv",
        "url": "https://raw.githubusercontent.com/Western-OC2-Lab/Intrusion-Detection-System-Using-Machine-Learning/main/datasets/CICIDS2017/Tuesday-WorkingHours.pcap_ISCX.csv",
        "description": "FTP-Patator, SSH-Patator — brute force attacks"
    },
    {
        "name": "Wednesday-workingHours.pcap_ISCX.csv",
        "url": "https://raw.githubusercontent.com/Western-OC2-Lab/Intrusion-Detection-System-Using-Machine-Learning/main/datasets/CICIDS2017/Wednesday-workingHours.pcap_ISCX.csv",
        "description": "DoS Hulk, DoS GoldenEye, Heartbleed"
    },
    {
        "name": "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        "url": "https://raw.githubusercontent.com/Western-OC2-Lab/Intrusion-Detection-System-Using-Machine-Learning/main/datasets/CICIDS2017/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        "description": "Web attacks — SQL injection, XSS, Brute Force"
    },
    {
        "name": "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
        "url": "https://raw.githubusercontent.com/Western-OC2-Lab/Intrusion-Detection-System-Using-Machine-Learning/main/datasets/CICIDS2017/Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
        "description": "Infiltration — lateral movement simulation"
    },
    {
        "name": "Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "url": "https://raw.githubusercontent.com/Western-OC2-Lab/Intrusion-Detection-System-Using-Machine-Learning/main/datasets/CICIDS2017/Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "description": "Botnet — C2 beaconing (Ares botnet)"
    },
    {
        "name": "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        "url": "https://raw.githubusercontent.com/Western-OC2-Lab/Intrusion-Detection-System-Using-Machine-Learning/main/datasets/CICIDS2017/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        "description": "DDoS + Port Scan"
    },
]


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hash of a file for tamper-evident logging."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path):
    """Download a file with progress reporting."""
    print(f"  Downloading {dest.name} ...")
    try:
        urllib.request.urlretrieve(url, dest)
        print(f"  Saved to {dest}")
    except Exception as e:
        print(f"  WARNING: Could not download {dest.name}: {e}")
        print(f"  Manual download URL: {url}")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {}

    print("=" * 60)
    print("SecOpsAI — CICIDS2017 Dataset Download")
    print("=" * 60)

    for entry in DATASET_FILES:
        dest = DATA_DIR / entry["name"]

        if dest.exists():
            print(f"\n[SKIP] {entry['name']} already exists")
        else:
            print(f"\n[DOWNLOAD] {entry['name']}")
            print(f"  Purpose: {entry['description']}")
            download_file(entry["url"], dest)

        if dest.exists():
            file_hash = sha256_file(dest)
            size_mb = dest.stat().st_size / (1024 * 1024)
            manifest[entry["name"]] = {
                "sha256": file_hash,
                "size_mb": round(size_mb, 2),
                "description": entry["description"]
            }
            print(f"  SHA-256: {file_hash[:16]}...  ({size_mb:.1f} MB)")

    # Save manifest for integrity verification on every pipeline run
    with open(MANIFEST_FILE, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[MANIFEST] Saved to {MANIFEST_FILE}")
    print(f"[DONE] {len(manifest)} files recorded\n")


if __name__ == "__main__":
    main()

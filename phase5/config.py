"""
SecOpsAI — Phase 5
Configuration module. Loads settings from environment variables with
sensible defaults for local development.

Security note: in production, API_KEYS and JWT_SECRET must come from a
secrets manager (Vault, AWS Secrets Manager) — never committed to source.
"""

import os
from pathlib import Path


class Settings:
    # ── API metadata ──────────────────────────────────────────────────────────
    APP_NAME    = "SecOpsAI Detection API"
    APP_VERSION = "1.0.0"
    DESCRIPTION = (
        "Production detection endpoint for SecOpsAI. "
        "Classifies network flow features as benign or malicious "
        "using a hardened XGBoost model."
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    MODEL_PATH = Path(os.getenv(
        "SECOPSAI_MODEL_PATH",
        str(Path(__file__).resolve().parent.parent / "models" / "hardened_xgboost.json")
    ))
    FEATURE_COLS = [
        "flow_duration_ms",
        "fwd_packet_length_mean",
        "bwd_packet_length_mean",
        "flow_bytes_per_second",
        "flow_packets_per_second",
        "flow_iat_std",
        "flow_iat_mean",
        "fwd_iat_std",
        "packet_length_variance",
        "down_up_ratio",
        "active_mean",
    ]

    # ── Authentication ────────────────────────────────────────────────────────
    # API keys mapped to client identifiers. In production load from a
    # secrets manager — comma-separated env var is fine for dev/demo.
    _raw_keys = os.getenv("SECOPSAI_API_KEYS", "demo-key-soc-analyst:soc_analyst,demo-key-admin:admin")
    API_KEYS = {}
    for pair in _raw_keys.split(","):
        if ":" in pair:
            key, role = pair.split(":", 1)
            API_KEYS[key.strip()] = role.strip()

    JWT_SECRET    = os.getenv("SECOPSAI_JWT_SECRET", "dev-secret-change-in-production-CHANGE-ME")
    JWT_ALGORITHM = "HS256"
    JWT_EXPIRE_MINUTES = 60

    # ── Rate limiting ─────────────────────────────────────────────────────────
    RATE_LIMIT_PER_MINUTE = int(os.getenv("SECOPSAI_RATE_LIMIT", "100"))

    # ── Database (audit log) ─────────────────────────────────────────────────
    DATABASE_URL = os.getenv(
        "SECOPSAI_DATABASE_URL",
        "postgresql://secopsai_app:app_pass_change_in_prod@localhost:5432/secopsai"
    )
    # If no DB available (e.g. local dev/test), audit logs fall back to file
    AUDIT_LOG_FILE = Path(os.getenv("SECOPSAI_AUDIT_LOG", "audit_log.jsonl"))

    # ── Performance ───────────────────────────────────────────────────────────
    LATENCY_P99_TARGET_MS = 200


settings = Settings()

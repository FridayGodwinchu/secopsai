"""
SecOpsAI — Phase 5
Audit logging module.

STRIDE Repudiation mitigation (RULE-R-001):
Every API action is recorded with subject, action, resource, and timestamp.
Writes to PostgreSQL audit_log table (append-only, INSERT-only grant).
Falls back to a local JSONL file if the database is unavailable —
ensures logging never blocks the request path, but every event is captured.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.config import settings

logger = logging.getLogger("secopsai.audit")


class AuditLogger:
    def __init__(self):
        self._engine = None
        self._init_db()

    def _init_db(self):
        try:
            from sqlalchemy import create_engine
            self._engine = create_engine(settings.DATABASE_URL, pool_pre_ping=True)
            # Quick connectivity check
            with self._engine.connect() as conn:
                conn.execute(__import__("sqlalchemy").text("SELECT 1"))
            logger.info("Audit logger connected to PostgreSQL")
        except Exception as e:
            logger.warning(f"Audit DB unavailable ({e}) — falling back to file log")
            self._engine = None

    def log(
        self,
        user_id: str,
        action: str,
        resource: str,
        ip_address: Optional[str] = None,
        detail: Optional[dict] = None,
    ):
        record = {
            "logged_at":  datetime.now(timezone.utc).isoformat(),
            "user_id":    user_id,
            "action":     action,
            "resource":   resource,
            "ip_address": ip_address,
            "detail":     detail or {},
        }

        if self._engine is not None:
            try:
                from sqlalchemy import text
                with self._engine.begin() as conn:
                    conn.execute(
                        text(
                            "INSERT INTO audit_log (user_id, action, resource, ip_address, detail) "
                            "VALUES (:user_id, :action, :resource, :ip_address, :detail)"
                        ),
                        {
                            "user_id":    user_id,
                            "action":     action,
                            "resource":   resource,
                            "ip_address": ip_address,
                            "detail":     json.dumps(detail or {}),
                        },
                    )
                return
            except Exception as e:
                logger.warning(f"Audit DB write failed ({e}) — falling back to file")

        # File fallback — append-only JSONL
        with open(settings.AUDIT_LOG_FILE, "a") as f:
            f.write(json.dumps(record) + "\n")


audit_logger = AuditLogger()

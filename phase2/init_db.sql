-- SecOpsAI — Phase 2, Step 5
-- PostgreSQL schema for storing engineered features and batch integrity log

-- ── Features table ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS features (
    id                       BIGSERIAL PRIMARY KEY,
    ingested_at              TIMESTAMPTZ DEFAULT NOW(),
    source_file              TEXT,
    batch_id                 INTEGER,

    -- The 11 engineered numeric features
    flow_duration_ms          DOUBLE PRECISION,
    fwd_packet_length_mean    DOUBLE PRECISION,
    bwd_packet_length_mean    DOUBLE PRECISION,
    flow_bytes_per_second     DOUBLE PRECISION,
    flow_packets_per_second   DOUBLE PRECISION,
    flow_iat_std              DOUBLE PRECISION,
    flow_iat_mean             DOUBLE PRECISION,
    fwd_iat_std               DOUBLE PRECISION,
    packet_length_variance    DOUBLE PRECISION,
    down_up_ratio             DOUBLE PRECISION,
    active_mean               DOUBLE PRECISION,

    -- Labels
    label_binary              SMALLINT NOT NULL CHECK (label_binary IN (0, 1)),
    label_multiclass          SMALLINT,
    label_raw                 TEXT,

    -- Outlier flag from validation step
    is_outlier                BOOLEAN DEFAULT FALSE
);

-- Index for fast label queries (model training splits)
CREATE INDEX idx_features_label ON features (label_binary);
CREATE INDEX idx_features_source ON features (source_file);
CREATE INDEX idx_features_ingested ON features (ingested_at);

-- ── Batch integrity log ────────────────────────────────────────────────────────
-- Append-only table — no UPDATE or DELETE permitted via application user
CREATE TABLE IF NOT EXISTS batch_integrity_log (
    id           BIGSERIAL PRIMARY KEY,
    logged_at    TIMESTAMPTZ DEFAULT NOW(),
    batch_id     INTEGER NOT NULL,
    source_file  TEXT,
    row_count    INTEGER,
    sha256_hash  CHAR(64) NOT NULL,
    validation_passed BOOLEAN NOT NULL,
    notes        TEXT
);

-- ── Audit log ─────────────────────────────────────────────────────────────────
-- Immutable record of every API action (required by project spec)
CREATE TABLE IF NOT EXISTS audit_log (
    id          BIGSERIAL PRIMARY KEY,
    logged_at   TIMESTAMPTZ DEFAULT NOW(),
    user_id     TEXT,
    action      TEXT NOT NULL,
    resource    TEXT,
    ip_address  INET,
    detail      JSONB
);

CREATE INDEX idx_audit_user ON audit_log (user_id);
CREATE INDEX idx_audit_action ON audit_log (action);
CREATE INDEX idx_audit_time ON audit_log (logged_at);

-- ── Application user (least-privilege) ────────────────────────────────────────
-- Create a restricted role for the API service — SELECT and INSERT only
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'secopsai_app') THEN
        CREATE ROLE secopsai_app LOGIN PASSWORD 'app_pass_change_in_prod';
    END IF;
END $$;

GRANT SELECT, INSERT ON features TO secopsai_app;
GRANT SELECT, INSERT ON batch_integrity_log TO secopsai_app;
GRANT SELECT, INSERT ON audit_log TO secopsai_app;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO secopsai_app;

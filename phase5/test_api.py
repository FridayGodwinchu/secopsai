"""
SecOpsAI — Phase 5
Integration test suite for the Detection API.

Covers:
  - Authentication (API key, JWT, missing/invalid credentials)
  - Input validation (out-of-range, NaN, malformed)
  - Detection endpoints (single + batch)
  - Rate limiting
  - Admin role enforcement
  - Latency requirement (p99 < 200ms)

Run: pytest --cov=app --cov-report=term-missing
"""

import json
import time
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.config import settings


client = TestClient(app)

VALID_FEATURES = {
    "flow_duration_ms": 1200.5,
    "fwd_packet_length_mean": 95.3,
    "bwd_packet_length_mean": 780.1,
    "flow_bytes_per_second": 7500.0,
    "flow_packets_per_second": 28.4,
    "flow_iat_std": 280000.0,
    "flow_iat_mean": 390000.0,
    "fwd_iat_std": 240000.0,
    "packet_length_variance": 1900.2,
    "down_up_ratio": 7.8,
    "active_mean": 48000.0,
}

# C2 beaconing-like features: low IAT std, low down/up ratio
SUSPICIOUS_FEATURES = {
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
}

API_KEY = next(iter(settings.API_KEYS.keys()))           # first configured key
ADMIN_KEY = next(k for k, v in settings.API_KEYS.items() if v == "admin")


# ── Health & root ─────────────────────────────────────────────────────────────

def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] in ("ok", "degraded")
    assert "model_version" in body


def test_root_endpoint():
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json()["service"] == settings.APP_NAME


def test_health_no_auth_required():
    """Health check must never require authentication (used by orchestrators)."""
    resp = client.get("/health")
    assert resp.status_code != 401


# ── Authentication ────────────────────────────────────────────────────────────

def test_detect_without_auth_returns_401():
    resp = client.post("/v1/detect", json={"features": VALID_FEATURES})
    assert resp.status_code == 401
    assert "error" in resp.json()


def test_detect_with_invalid_api_key_returns_401():
    resp = client.post(
        "/v1/detect",
        json={"features": VALID_FEATURES},
        headers={"X-API-Key": "totally-invalid-key"},
    )
    assert resp.status_code == 401


def test_detect_with_valid_api_key_succeeds():
    resp = client.post(
        "/v1/detect",
        json={"features": VALID_FEATURES},
        headers={"X-API-Key": API_KEY},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["verdict"] in ("benign", "malicious")
    assert "latency_ms" in body


def test_login_with_valid_credentials_returns_jwt():
    resp = client.post("/auth/token", json={"username": "analyst", "password": "analyst-demo-pass"})
    assert resp.status_code == 200
    body = resp.json()
    assert "access_token" in body
    assert body["token_type"] == "bearer"


def test_login_with_invalid_credentials_returns_401():
    resp = client.post("/auth/token", json={"username": "analyst", "password": "wrong-password"})
    assert resp.status_code == 401


def test_detect_with_jwt_succeeds():
    login_resp = client.post("/auth/token", json={"username": "analyst", "password": "analyst-demo-pass"})
    token = login_resp.json()["access_token"]

    resp = client.post(
        "/v1/detect",
        json={"features": VALID_FEATURES},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200


def test_detect_with_malformed_jwt_returns_401():
    resp = client.post(
        "/v1/detect",
        json={"features": VALID_FEATURES},
        headers={"Authorization": "Bearer not-a-real-token"},
    )
    assert resp.status_code == 401


def test_detect_with_malformed_auth_header_returns_401():
    resp = client.post(
        "/v1/detect",
        json={"features": VALID_FEATURES},
        headers={"Authorization": "NotBearer sometoken"},
    )
    assert resp.status_code == 401


# ── Input validation ──────────────────────────────────────────────────────────

def test_detect_rejects_negative_values():
    bad_features = dict(VALID_FEATURES)
    bad_features["flow_duration_ms"] = -100.0

    resp = client.post(
        "/v1/detect",
        json={"features": bad_features},
        headers={"X-API-Key": API_KEY},
    )
    assert resp.status_code == 422


def test_detect_rejects_missing_fields():
    incomplete = {"flow_duration_ms": 100.0}
    resp = client.post(
        "/v1/detect",
        json={"features": incomplete},
        headers={"X-API-Key": API_KEY},
    )
    assert resp.status_code == 422


def test_detect_rejects_out_of_range_values():
    bad_features = dict(VALID_FEATURES)
    bad_features["fwd_packet_length_mean"] = 999_999_999.0  # exceeds max 65535

    resp = client.post(
        "/v1/detect",
        json={"features": bad_features},
        headers={"X-API-Key": API_KEY},
    )
    assert resp.status_code == 422


def test_detect_rejects_nan_values():
    # httpx's json= encoder rejects NaN before sending, so build the raw body
    # manually. Python's json.loads (used by Starlette) accepts NaN by default,
    # letting it reach our Pydantic validator — which must then reject it.
    body_dict = {"features": dict(VALID_FEATURES)}
    raw = json.dumps(body_dict).replace('"flow_iat_std": 280000.0', '"flow_iat_std": NaN')

    resp = client.post(
        "/v1/detect",
        content=raw,
        headers={"X-API-Key": API_KEY, "Content-Type": "application/json"},
    )
    assert resp.status_code == 422


def test_detect_rejects_wrong_type():
    bad_features = dict(VALID_FEATURES)
    bad_features["flow_duration_ms"] = "not-a-number"

    resp = client.post(
        "/v1/detect",
        json={"features": bad_features},
        headers={"X-API-Key": API_KEY},
    )
    assert resp.status_code == 422


# ── Response contract — no score leakage ──────────────────────────────────────

def test_response_never_contains_raw_probability():
    resp = client.post(
        "/v1/detect",
        json={"features": VALID_FEATURES},
        headers={"X-API-Key": API_KEY},
    )
    body = resp.json()
    # Only verdict + severity tier — never raw model scores
    forbidden_keys = {"probability", "confidence", "score", "proba"}
    assert forbidden_keys.isdisjoint(body.keys())
    assert set(body.keys()) == {"flow_id", "verdict", "severity", "model_version", "latency_ms"}


def test_suspicious_traffic_flagged_with_severity():
    resp = client.post(
        "/v1/detect",
        json={"flow_id": "test-c2-001", "features": SUSPICIOUS_FEATURES},
        headers={"X-API-Key": API_KEY},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["flow_id"] == "test-c2-001"
    assert body["severity"] in ("none", "low", "medium", "high")


# ── Batch detection ───────────────────────────────────────────────────────────

def test_batch_detection_succeeds():
    payload = {"flows": [{"features": VALID_FEATURES}, {"features": SUSPICIOUS_FEATURES}]}
    resp = client.post("/v1/detect/batch", json=payload, headers={"X-API-Key": API_KEY})
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_flows"] == 2
    assert len(body["results"]) == 2


def test_batch_detection_rejects_empty_list():
    resp = client.post("/v1/detect/batch", json={"flows": []}, headers={"X-API-Key": API_KEY})
    assert resp.status_code == 422


def test_batch_detection_rejects_oversized_batch():
    """Batch capped at 100 flows — DoS mitigation."""
    flows = [{"features": VALID_FEATURES} for _ in range(101)]
    resp = client.post("/v1/detect/batch", json={"flows": flows}, headers={"X-API-Key": API_KEY})
    assert resp.status_code == 422


# ── Admin role enforcement ────────────────────────────────────────────────────

def test_admin_endpoint_requires_admin_role():
    """A non-admin API key must be rejected with 403."""
    non_admin_key = next(k for k, v in settings.API_KEYS.items() if v != "admin")
    resp = client.get("/v1/admin/model-info", headers={"X-API-Key": non_admin_key})
    assert resp.status_code == 403


def test_admin_endpoint_succeeds_with_admin_key():
    resp = client.get("/v1/admin/model-info", headers={"X-API-Key": ADMIN_KEY})
    assert resp.status_code == 200
    body = resp.json()
    assert "model_version" in body
    assert "features" in body


def test_admin_endpoint_requires_auth():
    resp = client.get("/v1/admin/model-info")
    assert resp.status_code == 401


# ── Rate limiting ─────────────────────────────────────────────────────────────

def test_rate_limit_headers_present():
    resp = client.post(
        "/v1/detect",
        json={"features": VALID_FEATURES},
        headers={"X-API-Key": API_KEY},
    )
    assert "X-RateLimit-Limit" in resp.headers
    assert "X-RateLimit-Remaining" in resp.headers


def test_rate_limit_enforced():
    """
    Send requests beyond the per-minute limit using a dedicated, isolated
    identity and confirm 429 is returned with Retry-After header.

    Uses a key not used by any other test so it doesn't share a rate-limit
    bucket with tests that run after it (e.g. the latency test).
    The rate limiter keys on the raw header value, regardless of whether
    it is a *valid* registered API key — so auth may return 401, but the
    middleware still counts the request and must eventually return 429.
    """
    limit = settings.RATE_LIMIT_PER_MINUTE
    if limit > 500:
        pytest.skip("Rate limit too high to exhaust in a unit test")

    isolated_key = "rate-limit-test-isolated-key"

    last_resp = None
    for _ in range(limit + 5):
        last_resp = client.post(
            "/v1/detect",
            json={"features": VALID_FEATURES},
            headers={"X-API-Key": isolated_key},
        )
        if last_resp.status_code == 429:
            break

    assert last_resp.status_code == 429
    assert "Retry-After" in last_resp.headers


# ── Latency requirement (p99 < 200ms) ─────────────────────────────────────────

def test_latency_under_target():
    """
    Runs 30 sequential requests and checks the p99 latency is under
    the 200ms target from the project spec.
    """
    latencies = []
    for _ in range(30):
        start = time.perf_counter()
        resp = client.post(
            "/v1/detect",
            json={"features": VALID_FEATURES},
            headers={"X-API-Key": API_KEY},
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        assert resp.status_code == 200
        latencies.append(elapsed_ms)

    latencies.sort()
    p99_index = int(len(latencies) * 0.99)
    p99 = latencies[min(p99_index, len(latencies) - 1)]

    print(f"\np99 latency: {p99:.2f}ms (target: {settings.LATENCY_P99_TARGET_MS}ms)")
    assert p99 < settings.LATENCY_P99_TARGET_MS


# ── OpenAPI spec availability ─────────────────────────────────────────────────

def test_openapi_spec_available():
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    spec = resp.json()
    assert spec["info"]["title"] == settings.APP_NAME
    assert "/v1/detect" in spec["paths"]


def test_docs_available():
    resp = client.get("/docs")
    assert resp.status_code == 200

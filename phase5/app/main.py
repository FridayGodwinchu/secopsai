"""
SecOpsAI — Phase 5
Production Detection API.

FastAPI service exposing the hardened ML detection model with:
  - JWT + API key authentication (auth.py)
  - Sliding window rate limiting (rate_limit.py)
  - Strict input validation (schemas.py)
  - Immutable audit logging (audit.py)
  - Binary-only output — no raw confidence scores

Run locally:
    uvicorn app.main:app --reload --port 8000

OpenAPI docs available at /docs once running.
"""

import logging
import time
from datetime import datetime, timezone

from fastapi import FastAPI, Request, Depends, HTTPException, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder

from app.config import settings
from app.schemas import (
    DetectionRequest, BatchDetectionRequest, BatchDetectionResponse,
    DetectionVerdict, HealthResponse, TokenRequest, TokenResponse,
)
from app.auth import require_auth, require_admin, create_access_token, AuthContext
from app.rate_limit import rate_limit_middleware
from app.audit import audit_logger
from app.model import detection_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("secopsai.api")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=settings.DESCRIPTION,
)

# ── Middleware ────────────────────────────────────────────────────────────────

app.middleware("http")(rate_limit_middleware)


@app.middleware("http")
async def add_latency_header(request: Request, call_next):
    """Adds X-Process-Time header — used by integration tests to verify p99 < 200ms."""
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.3f}"
    return response


# ── Exception handlers ───────────────────────────────────────────────────────

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Custom handler for Pydantic validation failures.

    Bug fix / hardening note (STRIDE Denial of Service):
    Starlette's default JSONResponse uses allow_nan=False. If a request
    contains NaN or Infinity, Pydantic's error detail echoes the offending
    value back verbatim — and the default validation handler then crashes
    with an unhandled 500 trying to serialize that NaN into the response.
    An attacker could exploit this to turn malformed input into a crash
    (DoS) rather than a clean 422. This handler sanitizes non-finite floats
    in the error detail before serialization so we always return a clean 422.
    """
    import math

    def sanitize(obj):
        if isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                return str(obj)
            return obj
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [sanitize(v) for v in obj]
        return obj

    errors = sanitize(jsonable_encoder(exc.errors()))

    audit_logger.log(
        user_id="anonymous",
        action="validation_failure",
        resource=str(request.url.path),
        ip_address=request.client.host if request.client else None,
        detail={"error_count": len(errors)},
    )

    return JSONResponse(status_code=422, content={"error": "Validation failed", "details": errors})


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """
    Ensures error responses never leak internal details (stack traces,
    model internals). Also logs auth/validation failures to the audit trail.
    """
    if exc.status_code in (401, 403):
        audit_logger.log(
            user_id="anonymous",
            action="auth_failure",
            resource=str(request.url.path),
            ip_address=request.client.host if request.client else None,
            detail={"status_code": exc.status_code, "detail": exc.detail},
        )
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail},
        headers=getattr(exc, "headers", None) or {},
    )


# ── Health endpoint (no auth — used by Docker/Kubernetes liveness probes) ──────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    return HealthResponse(
        status="ok" if detection_model.is_loaded() else "degraded",
        model_loaded=detection_model.is_loaded(),
        model_version=detection_model.version,
        api_version=settings.APP_VERSION,
    )


# ── Auth endpoint ─────────────────────────────────────────────────────────────

@app.post("/auth/token", response_model=TokenResponse, tags=["Auth"])
async def login(creds: TokenRequest, request: Request):
    """
    Issues a JWT for SOC analyst dashboard sessions.

    Demo implementation — in production this validates against an identity
    provider (LDAP/OIDC). Hardcoded demo users for the assessment environment.
    """
    demo_users = {
        "analyst": {"password": "analyst-demo-pass", "role": "soc_analyst"},
        "admin":   {"password": "admin-demo-pass",   "role": "admin"},
    }

    user = demo_users.get(creds.username)
    if user is None or user["password"] != creds.password:
        audit_logger.log(
            user_id=creds.username,
            action="login_failure",
            resource="/auth/token",
            ip_address=request.client.host if request.client else None,
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )

    token = create_access_token(subject=creds.username, role=user["role"])

    audit_logger.log(
        user_id=creds.username,
        action="login_success",
        resource="/auth/token",
        ip_address=request.client.host if request.client else None,
    )

    return TokenResponse(
        access_token=token,
        expires_in_minutes=settings.JWT_EXPIRE_MINUTES,
    )


# ── Detection endpoints ──────────────────────────────────────────────────────

@app.post("/v1/detect", response_model=DetectionVerdict, tags=["Detection"])
async def detect(
    payload: DetectionRequest,
    request: Request,
    auth: AuthContext = Depends(require_auth),
):
    """
    Classify a single network flow as benign or malicious.

    Returns binary verdict and severity tier only — never raw model
    probability scores (prevents oracle-style evasion probing).
    """
    if not detection_model.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")

    result = detection_model.predict_one(payload.features, payload.flow_id)

    audit_logger.log(
        user_id=auth.subject,
        action="detect",
        resource="/v1/detect",
        ip_address=request.client.host if request.client else None,
        detail={"flow_id": payload.flow_id, "verdict": result.verdict, "severity": result.severity},
    )

    if result.latency_ms > settings.LATENCY_P99_TARGET_MS:
        logger.warning(
            f"Latency target exceeded: {result.latency_ms:.2f}ms > "
            f"{settings.LATENCY_P99_TARGET_MS}ms target"
        )

    return result


@app.post("/v1/detect/batch", response_model=BatchDetectionResponse, tags=["Detection"])
async def detect_batch(
    payload: BatchDetectionRequest,
    request: Request,
    auth: AuthContext = Depends(require_auth),
):
    """
    Classify up to 100 flows in a single request.
    Batch size is capped to prevent resource-exhaustion DoS (RULE-D-001).
    """
    if not detection_model.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")

    start = time.perf_counter()

    requests_list = [(f.flow_id, f.features) for f in payload.flows]
    results = detection_model.predict_batch(requests_list)

    processing_ms = (time.perf_counter() - start) * 1000
    malicious_count = sum(1 for r in results if r.verdict == "malicious")

    audit_logger.log(
        user_id=auth.subject,
        action="detect_batch",
        resource="/v1/detect/batch",
        ip_address=request.client.host if request.client else None,
        detail={"total_flows": len(results), "malicious_count": malicious_count},
    )

    return BatchDetectionResponse(
        results=results,
        total_flows=len(results),
        malicious_count=malicious_count,
        processing_time_ms=round(processing_ms, 3),
    )


# ── Admin endpoints ───────────────────────────────────────────────────────────

@app.get("/v1/admin/model-info", tags=["Admin"])
async def model_info(auth: AuthContext = Depends(require_admin)):
    """Admin-only endpoint — model metadata. Requires 'admin' role."""
    audit_logger.log(
        user_id=auth.subject,
        action="view_model_info",
        resource="/v1/admin/model-info",
    )
    return {
        "model_version": detection_model.version,
        "model_loaded":  detection_model.is_loaded(),
        "feature_count": len(settings.FEATURE_COLS),
        "features":      settings.FEATURE_COLS,
        "rate_limit_per_minute": settings.RATE_LIMIT_PER_MINUTE,
    }


# ── Root ──────────────────────────────────────────────────────────────────────

@app.get("/", tags=["System"])
async def root():
    return {
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs":    "/docs",
        "health":  "/health",
    }

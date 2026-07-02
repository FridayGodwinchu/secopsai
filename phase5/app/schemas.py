"""
SecOpsAI — Phase 5
Pydantic schemas for request/response validation.

Strict validation on every input field — required by STRIDE
Tampering mitigation (RULE-T-001: reject malformed/out-of-range inputs
before they reach the model).
"""

from typing import Optional, List
from pydantic import BaseModel, Field, field_validator


# ── Detection request ─────────────────────────────────────────────────────────

class FlowFeatures(BaseModel):
    """
    A single network flow's engineered features.
    Field constraints mirror the range checks from Phase 2 validate_pipeline.py —
    the API enforces the same integrity rules as the data pipeline.
    """

    flow_duration_ms: float = Field(
        ..., ge=0, le=1_000_000_000,
        description="Flow duration in milliseconds. Must be non-negative."
    )
    fwd_packet_length_mean: float = Field(
        ..., ge=0, le=65535,
        description="Mean forward packet length in bytes."
    )
    bwd_packet_length_mean: float = Field(
        ..., ge=0, le=65535,
        description="Mean backward packet length in bytes."
    )
    flow_bytes_per_second: float = Field(
        ..., ge=0, le=1_000_000_000,
        description="Flow throughput in bytes per second."
    )
    flow_packets_per_second: float = Field(
        ..., ge=0, le=1_000_000,
        description="Flow rate in packets per second."
    )
    flow_iat_std: float = Field(
        ..., ge=0, le=1_000_000_000,
        description="Standard deviation of inter-arrival time (microseconds)."
    )
    flow_iat_mean: float = Field(
        ..., ge=0, le=1_000_000_000,
        description="Mean inter-arrival time (microseconds)."
    )
    fwd_iat_std: float = Field(
        ..., ge=0, le=1_000_000_000,
        description="Standard deviation of forward inter-arrival time."
    )
    packet_length_variance: float = Field(
        ..., ge=0, le=1_000_000_000,
        description="Variance of packet lengths within the flow."
    )
    down_up_ratio: float = Field(
        ..., ge=0, le=10_000,
        description="Ratio of download to upload bytes."
    )
    active_mean: float = Field(
        ..., ge=0, le=1_000_000_000,
        description="Mean active time of the flow (microseconds)."
    )

    @field_validator("*", mode="before")
    @classmethod
    def reject_non_finite(cls, v):
        """Reject NaN / Infinity — these can be used to crash or confuse the model."""
        if isinstance(v, float):
            import math
            if math.isnan(v) or math.isinf(v):
                raise ValueError("NaN and Infinity values are not permitted")
        return v

    class Config:
        json_schema_extra = {
            "example": {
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
        }


class DetectionRequest(BaseModel):
    """Single or batch detection request."""
    flow_id: Optional[str] = Field(
        default=None, max_length=128,
        description="Optional client-supplied identifier for correlation."
    )
    features: FlowFeatures


class BatchDetectionRequest(BaseModel):
    """Batch of flows — capped to prevent resource exhaustion (DoS mitigation)."""
    flows: List[DetectionRequest] = Field(..., min_length=1, max_length=100)


# ── Detection response ────────────────────────────────────────────────────────

class DetectionVerdict(BaseModel):
    """
    Binary verdict only — NEVER expose raw model confidence scores.
    STRIDE Information Disclosure mitigation: prevents oracle-style
    probing attacks (e.g. ZOO) that use score feedback to craft evasion.
    """
    flow_id: Optional[str] = None
    verdict: str = Field(..., description="'malicious' or 'benign'")
    severity: str = Field(..., description="'low', 'medium', 'high', or 'none'")
    model_version: str
    latency_ms: float


class BatchDetectionResponse(BaseModel):
    results: List[DetectionVerdict]
    total_flows: int
    malicious_count: int
    processing_time_ms: float


# ── Auth schemas ──────────────────────────────────────────────────────────────

class TokenRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int


# ── Health/status ─────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    api_version: str

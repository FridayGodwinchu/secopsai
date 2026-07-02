"""
SecOpsAI — Phase 5
Authentication module.

Supports two schemes:
  1. API key via 'X-API-Key' header — simple, used for service-to-service calls
  2. JWT bearer token — used for SOC analyst dashboard sessions

Both are validated on every protected endpoint. Unauthenticated requests
return 401 — they NEVER reach the model (STRIDE: Elevation of Privilege mitigation).
"""

from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import Header, HTTPException, status, Depends
from jose import jwt, JWTError
from pydantic import BaseModel

from app.config import settings


class AuthContext(BaseModel):
    """Identity of the authenticated caller — used in audit logs."""
    subject: str
    role: str
    method: str   # "api_key" or "jwt"


# ── API key authentication ────────────────────────────────────────────────────

def verify_api_key(x_api_key: Optional[str] = Header(default=None)) -> Optional[AuthContext]:
    """Validates X-API-Key header. Returns None if no key supplied (try JWT next)."""
    if x_api_key is None:
        return None

    role = settings.API_KEYS.get(x_api_key)
    if role is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    return AuthContext(subject=f"apikey:{x_api_key[:8]}...", role=role, method="api_key")


# ── JWT authentication ────────────────────────────────────────────────────────

def create_access_token(subject: str, role: str) -> str:
    """Issue a JWT for SOC analyst dashboard sessions."""
    expire = datetime.now(timezone.utc) + timedelta(minutes=settings.JWT_EXPIRE_MINUTES)
    payload = {"sub": subject, "role": role, "exp": expire}
    return jwt.encode(payload, settings.JWT_SECRET, algorithm=settings.JWT_ALGORITHM)


def verify_jwt(authorization: Optional[str] = Header(default=None)) -> Optional[AuthContext]:
    """Validates 'Authorization: Bearer <token>' header. Returns None if absent."""
    if authorization is None:
        return None

    if not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authorization header format",
        )

    token = authorization.split(" ", 1)[1]
    try:
        payload = jwt.decode(token, settings.JWT_SECRET, algorithms=[settings.JWT_ALGORITHM])
    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return AuthContext(subject=payload["sub"], role=payload["role"], method="jwt")


# ── Combined dependency ───────────────────────────────────────────────────────

def require_auth(
    api_key_ctx: Optional[AuthContext] = Depends(verify_api_key),
    jwt_ctx: Optional[AuthContext]     = Depends(verify_jwt),
) -> AuthContext:
    """
    Requires EITHER a valid API key OR a valid JWT.
    If neither is supplied, returns 401.
    This is the dependency every protected endpoint declares.
    """
    ctx = api_key_ctx or jwt_ctx
    if ctx is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required — supply X-API-Key or Authorization: Bearer <token>",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return ctx


def require_admin(ctx: AuthContext = Depends(require_auth)) -> AuthContext:
    """Requires the authenticated caller to have the 'admin' role."""
    if ctx.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin role required for this endpoint",
        )
    return ctx

"""
SecOpsAI — Phase 5
Rate limiting middleware.

In-memory sliding window rate limiter, keyed by authenticated identity
(API key or JWT subject). Falls back to client IP for unauthenticated
requests (which will be rejected by auth anyway, but we still rate-limit
to slow down credential-stuffing attempts).

STRIDE Denial of Service mitigation (RULE-D-001):
  - 100 requests/minute per identity, per project spec
  - Returns 429 Too Many Requests with Retry-After header

Production note: for multi-instance deployments, replace the in-memory
dict with Redis (INCR + TTL) so limits are shared across replicas.
"""

import time
from collections import defaultdict, deque
from threading import Lock

from fastapi import Request, HTTPException, status
from fastapi.responses import JSONResponse

from app.config import settings


class SlidingWindowRateLimiter:
    def __init__(self, limit_per_minute: int):
        self.limit  = limit_per_minute
        self.window = 60.0  # seconds
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = Lock()

    def check(self, identity: str) -> tuple[bool, int]:
        """
        Returns (allowed, retry_after_seconds).
        Records the hit if allowed.
        """
        now = time.time()
        with self._lock:
            window = self._hits[identity]

            # Drop timestamps outside the window
            while window and window[0] <= now - self.window:
                window.popleft()

            if len(window) >= self.limit:
                retry_after = int(self.window - (now - window[0])) + 1
                return False, retry_after

            window.append(now)
            return True, 0

    def current_count(self, identity: str) -> int:
        now = time.time()
        with self._lock:
            window = self._hits[identity]
            while window and window[0] <= now - self.window:
                window.popleft()
            return len(window)


# Shared limiter instance
rate_limiter = SlidingWindowRateLimiter(settings.RATE_LIMIT_PER_MINUTE)


def get_client_identity(request: Request) -> str:
    """
    Derives a rate-limit identity from the request.
    Prefers API key, then JWT subject (already validated by auth dependency
    if present in request.state), falls back to client IP.
    """
    api_key = request.headers.get("x-api-key")
    if api_key:
        return f"key:{api_key[:8]}"

    auth_header = request.headers.get("authorization")
    if auth_header and auth_header.startswith("Bearer "):
        # Use a hash of the token as identity — avoid decoding here to keep
        # the middleware lightweight and dependency-free.
        return f"jwt:{hash(auth_header) % 100000}"

    client_host = request.client.host if request.client else "unknown"
    return f"ip:{client_host}"


async def rate_limit_middleware(request: Request, call_next):
    """
    FastAPI middleware enforcing the sliding window rate limit.
    Health checks and docs endpoints are exempt.
    """
    exempt_paths = {"/health", "/docs", "/openapi.json", "/redoc"}
    if request.url.path in exempt_paths:
        return await call_next(request)

    identity = get_client_identity(request)
    allowed, retry_after = rate_limiter.check(identity)

    if not allowed:
        from app.audit import audit_logger
        audit_logger.log(
            user_id="anonymous",
            action="rate_limit_exceeded",
            resource=str(request.url.path),
            ip_address=request.client.host if request.client else None,
            detail={"identity": identity, "limit": settings.RATE_LIMIT_PER_MINUTE},
        )
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"error": f"Rate limit exceeded: {settings.RATE_LIMIT_PER_MINUTE} requests/minute"},
            headers={"Retry-After": str(retry_after)},
        )

    response = await call_next(request)
    response.headers["X-RateLimit-Limit"]     = str(settings.RATE_LIMIT_PER_MINUTE)
    response.headers["X-RateLimit-Remaining"] = str(
        max(0, settings.RATE_LIMIT_PER_MINUTE - rate_limiter.current_count(identity))
    )
    return response

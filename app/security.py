"""Production protection layer for the MediCrew Adherence API.

Provides dependency-free (stdlib + Starlette) hardening:

  * API-key authentication (X-API-Key / Authorization: Bearer)
  * Per-client rate limiting with a sliding window
  * Request body size limit (DoS / memory protection)
  * Security response headers (HSTS, X-Content-Type-Options, ...)
  * Host allow-listing (Trusted Host)
  * Global exception handlers that never leak internals / PII
  * PII-safe structured logging (patient identifiers are hashed)

All behaviour is driven by `app.config.settings`, so the same code runs
locally, in CI, and on Render without changes.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import threading
import time
from collections import deque
from typing import Optional

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware

from app.config import settings

logger = logging.getLogger("medicrew.security")

_SAFE_HEADER = None
_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
}


# --------------------------------------------------------------------------- #
# PII-safe logging
# --------------------------------------------------------------------------- #
def redact(value: Optional[str]) -> str:
    """Return a stable, non-reversible hash of a patient identifier.

    Logs never contain real patient_ids or medication names; they carry only a
    fixed-length digest plus a 4-char prefix for human readability.
    """
    if not value:
        return "unknown"
    digest = hmac.new(
        settings.log_salt.encode("utf-8"),
        value.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"{value[:4]}…{digest[:8]}"


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root = logging.getLogger("medicrew")
    root.handlers = [handler]
    root.setLevel(logging.INFO)


# --------------------------------------------------------------------------- #
# Rate limiting (sliding window, in-memory, thread-safe)
# --------------------------------------------------------------------------- #
class RateLimiter:
    """Per-key sliding-window rate limiter.

    `key` is normally the client IP. Stores timestamps in a deque and prunes
    anything outside the window on every call, so memory stays bounded.
    """

    def __init__(self, limit: int, window_seconds: int) -> None:
        self.limit = max(1, limit)
        self.window = max(1, window_seconds)
        self._store: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def is_allowed(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window
        with self._lock:
            dq = self._store.get(key)
            if dq is None:
                dq = deque()
                self._store[key] = dq
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.limit:
                return False, max(0, int(dq[0] + self.window - now))
            dq.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._store.clear()


def client_key(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# --------------------------------------------------------------------------- #
# Middleware
# --------------------------------------------------------------------------- #
class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        if settings.enable_security_headers:
            for k, v in _SECURITY_HEADERS.items():
                response.headers.setdefault(k, v)
            if request.url.scheme == "https":
                response.headers.setdefault(
                    "Strict-Transport-Security",
                    "max-age=31536000; includeSubDomains",
                )
        return response


class RequestSizeLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        length = request.headers.get("content-length")
        if length and length.isdigit():
            if int(length) > settings.max_request_bytes:
                return JSONResponse(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    content={
                        "error": "payload_too_large",
                        "detail": f"Request body exceeds {settings.max_request_bytes} bytes.",
                    },
                )
        return await call_next(request)


class TrustedHostMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, allowed: list[str]) -> None:
        super().__init__(app)
        self.allowed = allowed

    async def dispatch(self, request: Request, call_next):
        host = request.headers.get("host", "").split(":")[0].lower()
        if self.allowed and host not in self.allowed:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"error": "bad_host", "detail": "Untrusted Host header."},
            )
        return await call_next(request)


# --------------------------------------------------------------------------- #
# Authentication
# --------------------------------------------------------------------------- #
class UnauthorizedError(Exception):
    pass


def verify_api_key(request: Request) -> None:
    """FastAPI dependency: enforce API-key auth when enabled.

    Accepts `X-API-Key: <key>` or `Authorization: Bearer <key>`.
    Raises 401 on missing/invalid credentials.
    """
    if not settings.auth_enabled:
        return
    provided = request.headers.get("x-api-key")
    if not provided and request.headers.get("authorization", "").lower().startswith("bearer "):
        provided = request.headers["authorization"][7:].strip()
    if not provided or not hmac.compare_digest(provided, settings.api_key):
        raise UnauthorizedError()


# --------------------------------------------------------------------------- #
# Exception handlers (no internal leakage)
# --------------------------------------------------------------------------- #
def _err(code: int, error: str, detail: str) -> JSONResponse:
    return JSONResponse(status_code=code, content={"error": error, "detail": detail})


async def validation_handler(request: Request, exc: RequestValidationError):
    return _err(
        status.HTTP_422_UNPROCESSABLE_ENTITY,
        "validation_error",
        "Request validation failed. Check the required fields and value formats.",
    )


async def unauthorized_handler(request: Request, exc: UnauthorizedError):
    return JSONResponse(
        status_code=status.HTTP_401_UNAUTHORIZED,
        headers={"WWW-Authenticate": "Bearer"},
        content={"error": "unauthorized", "detail": "A valid API key is required."},
    )


async def http_error_handler(request: Request, exc: Exception):
    from fastapi import HTTPException

    if isinstance(exc, HTTPException):
        return _err(exc.status_code, "http_error", str(exc.detail))
    logger.exception("Unhandled error (patient=%s)", redact(request.headers.get("x-patient-id")))
    return _err(
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "internal_error",
        "An unexpected error occurred. The incident has been logged.",
    )


# --------------------------------------------------------------------------- #
# Wiring
# --------------------------------------------------------------------------- #
def setup_security(app: FastAPI, limiter: Optional[RateLimiter] = None) -> RateLimiter:
    """Attach all protection middleware, handlers and rate limiter to `app`."""
    if limiter is None:
        limiter = RateLimiter(settings.rate_limit_per_window, settings.rate_limit_window_seconds)
    app.state.limiter = limiter

    allowed = settings.allowed_origin_list
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed,
        allow_credentials=("*" not in allowed),
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        max_age=600,
    )
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(RequestSizeLimitMiddleware)
    if settings.trusted_host_list:
        app.add_middleware(TrustedHostMiddleware, allowed=settings.trusted_host_list)

    app.add_exception_handler(RequestValidationError, validation_handler)
    app.add_exception_handler(UnauthorizedError, unauthorized_handler)
    app.add_exception_handler(Exception, http_error_handler)

    return limiter


def add_rate_limit(app: FastAPI) -> None:
    """Add a final middleware that enforces the rate limiter (skips /health)."""

    class _RateLimit(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next):
            limiter: RateLimiter = request.app.state.limiter
            if request.url.path == "/health":
                return await call_next(request)
            allowed, retry = limiter.is_allowed(client_key(request))
            if not allowed:
                resp = _err(
                    status.HTTP_429_TOO_MANY_REQUESTS,
                    "rate_limited",
                    "Too many requests. Please slow down and retry later.",
                )
                resp.headers["Retry-After"] = str(retry)
                return resp
            return await call_next(request)

    app.add_middleware(_RateLimit)

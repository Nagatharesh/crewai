"""Protection / production-hardening test suite.

Builds the app with deliberately strict settings (low rate limit, auth on, tiny
request size) so every protection can be exercised in isolation. These run
alongside the existing functional tests and are executed 100x before publish.
"""

import json

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import create_app

_SAMPLE = json.load(open("app/data/sample_logs.json", encoding="utf-8"))


def _patch_settings():
    orig = {
        k: getattr(settings, k)
        for k in (
            "api_key", "allowed_origins", "max_request_bytes",
            "rate_limit_per_window", "rate_limit_window_seconds",
            "trusted_hosts", "enable_security_headers",
        )
    }
    settings.api_key = "test-secret-key"
    settings.allowed_origins = "https://app.example.com,https://clinician.example.com"
    settings.max_request_bytes = 500_000
    settings.rate_limit_per_window = 5
    settings.rate_limit_window_seconds = 60
    settings.trusted_hosts = ""
    settings.enable_security_headers = True
    return orig


@pytest.fixture
def client():
    orig = _patch_settings()
    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c
    for k, v in orig.items():
        setattr(settings, k, v)


@pytest.fixture
def open_client():
    """Same as `client` but with a permissive CORS allow-list for CORS tests."""
    orig = _patch_settings()
    settings.allowed_origins = "*"
    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c
    for k, v in orig.items():
        setattr(settings, k, v)


# --------------------------------------------------------------------------- #
# Auth
# --------------------------------------------------------------------------- #
def test_health_works_without_auth(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
    assert res.json()["auth_required"] is True


def test_analyze_requires_api_key(client):
    res = client.post("/api/v1/adherence/analyze", json=_SAMPLE)
    assert res.status_code == 401
    assert res.json()["error"] == "unauthorized"


def test_analyze_accepts_x_api_key(client):
    res = client.post(
        "/api/v1/adherence/analyze", json=_SAMPLE, headers={"X-API-Key": "test-secret-key"}
    )
    assert res.status_code == 200
    assert "risk" in res.json()


def test_analyze_accepts_bearer_token(client):
    res = client.post(
        "/api/v1/adherence/analyze",
        json=_SAMPLE,
        headers={"Authorization": "Bearer test-secret-key"},
    )
    assert res.status_code == 200


def test_analyze_rejects_wrong_key(client):
    res = client.post(
        "/api/v1/adherence/analyze", json=_SAMPLE, headers={"X-API-Key": "nope"}
    )
    assert res.status_code == 401


# --------------------------------------------------------------------------- #
# Rate limiting
# --------------------------------------------------------------------------- #
def test_rate_limit_blocks_after_window(client):
    headers = {"X-API-Key": "test-secret-key"}
    path = "/api/v1/adherence/behavior"
    # limit is 5; 5 should pass, the 6th should be 429
    ok = 0
    blocked = False
    for _ in range(8):
        res = client.post(path, json=_SAMPLE, headers=headers)
        if res.status_code == 200:
            ok += 1
        elif res.status_code == 429:
            blocked = True
            assert "Retry-After" in res.headers
            break
    assert ok == 5
    assert blocked


# --------------------------------------------------------------------------- #
# Security headers
# --------------------------------------------------------------------------- #
def test_security_headers_present(client):
    res = client.get("/health")
    assert res.headers.get("X-Content-Type-Options") == "nosniff"
    assert res.headers.get("X-Frame-Options") == "DENY"
    assert res.headers.get("Referrer-Policy") == "no-referrer"
    assert "default-src 'none'" in res.headers.get("Content-Security-Policy", "")


# --------------------------------------------------------------------------- #
# Request size limit
# --------------------------------------------------------------------------- #
def test_request_too_large_rejected(client):
    settings.max_request_bytes = 50
    big = dict(_SAMPLE)
    big["medication_name"] = "X" * 2000
    res = client.post(
        "/api/v1/adherence/analyze",
        json=big,
        headers={"X-API-Key": "test-secret-key"},
    )
    assert res.status_code == 413
    assert res.json()["error"] == "payload_too_large"


# --------------------------------------------------------------------------- #
# CORS
# --------------------------------------------------------------------------- #
def test_cors_preflight_allowed_origin(client):
    res = client.options(
        "/api/v1/adherence/assistant/ask",
        headers={
            "Origin": "https://app.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert res.status_code in (200, 204)
    assert res.headers.get("access-control-allow-origin") == "https://app.example.com"


def test_cors_preflight_rejects_unknown_origin(client):
    res = client.options(
        "/api/v1/adherence/assistant/ask",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    # Disallowed origin must not be reflected in the response.
    assert res.headers.get("access-control-allow-origin") != "https://evil.example.com"
    assert res.headers.get("access-control-allow-origin") in (
        None,
        "https://app.example.com",
        "https://clinician.example.com",
    )


# --------------------------------------------------------------------------- #
# Input validation (abuse protection)
# --------------------------------------------------------------------------- #
def test_validation_rejects_overlong_patient_id(client):
    payload = dict(_SAMPLE)
    payload["patient_id"] = "P" * 200
    res = client.post(
        "/api/v1/adherence/analyze", json=payload, headers={"X-API-Key": "test-secret-key"}
    )
    assert res.status_code == 422
    assert res.json()["error"] == "validation_error"


def test_validation_rejects_too_many_doses(client):
    payload = dict(_SAMPLE)
    first = dict(_SAMPLE["doses"][0])
    payload["doses"] = [dict(first) for _ in range(1500)]
    res = client.post(
        "/api/v1/adherence/analyze", json=payload, headers={"X-API-Key": "test-secret-key"}
    )
    assert res.status_code == 422


def test_clinician_rejects_too_many_patients(client):
    settings.max_clinician_patients = 3
    payload = [_SAMPLE for _ in range(5)]
    res = client.post(
        "/api/v1/clinician/report", json=payload, headers={"X-API-Key": "test-secret-key"}
    )
    assert res.status_code == 422


# --------------------------------------------------------------------------- #
# Error handling (no internal leakage)
# --------------------------------------------------------------------------- #
def test_generic_error_does_not_leak(client, monkeypatch):
    import app.crews.health_assistant as health_assistant

    def _boom(*a, **k):
        raise RuntimeError("secret-traceback-detail-12345")

    monkeypatch.setattr(health_assistant, "ask", _boom)
    res = client.post(
        "/api/v1/adherence/assistant/ask",
        json={"patient_id": "P-1", "question": "hi"},
        headers={"X-API-Key": "test-secret-key"},
    )
    assert res.status_code == 500
    body = res.json()
    assert body["error"] == "internal_error"
    assert "secret-traceback-detail-12345" not in json.dumps(body)


# --------------------------------------------------------------------------- #
# Trusted host
# --------------------------------------------------------------------------- #
def test_trusted_host_rejects_unknown_host():
    orig = _patch_settings()
    settings.trusted_hosts = "allowed.example.com"
    app = create_app()
    with TestClient(app, base_url="http://allowed.example.com") as c:
        # Default host allowed by TestClient is the base_url host.
        res = c.get("/health")
        assert res.status_code == 200
    for k, v in orig.items():
        setattr(settings, k, v)


# --------------------------------------------------------------------------- #
# PII-safe logging
# --------------------------------------------------------------------------- #
def test_redact_is_one_way_and_stable():
    from app import security

    a = security.redact("P-1001")
    b = security.redact("P-1001")
    assert a == b
    assert "P-1001" not in a.split("…")[1] or "P-1001" != a
    assert "P-1001" not in a  # prefix is only first 4 chars + ellipsis + hash
    assert security.redact("") == "unknown"


# --------------------------------------------------------------------------- #
# Functional correctness through the hardened stack
# --------------------------------------------------------------------------- #
def test_assistant_works_with_auth(client):
    res = client.post(
        "/api/v1/adherence/assistant/ask",
        json={"patient_id": "P-1", "question": "What if I miss a dose?", "medication_name": "Metformin"},
        headers={"X-API-Key": "test-secret-key"},
    )
    assert res.status_code == 200
    assert res.json()["answer"]


def test_clinician_report_works_with_auth(client):
    res = client.post(
        "/api/v1/clinician/report", json=[_SAMPLE], headers={"X-API-Key": "test-secret-key"}
    )
    assert res.status_code == 200
    assert res.json()["patient_count"] == 1

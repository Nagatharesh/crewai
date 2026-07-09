"""Test client for the MediCrew Adherence API.

Hits a running server (default http://127.0.0.1:8000) with realistic sample
data and prints the responses. Replace the SAMPLE data below to test other
patients / medications.

Usage:
    uvicorn app.main:app --reload          # in one terminal
    python apitest.py                       # in another terminal

Requires the `httpx` package (already in requirements.txt).
"""

from __future__ import annotations

import httpx
import os

BASE_URL = os.getenv("MEDICREW_API_URL", "http://127.0.0.1:8000")
API = f"{BASE_URL}/api/v1"
HEADERS = {"Content-Type": "application/json"}


# --------------------------------------------------------------------------- #
# Sample data (edit these JSON blocks to test different scenarios)
# --------------------------------------------------------------------------- #
SAMPLE_LOG = {
    "patient_id": "P-1001",
    "medication_name": "Metformin",
    "doses": [
        {"date": "2026-06-30", "scheduled_time": "09:00", "taken": True, "taken_time": "09:14", "period": "morning"},
        {"date": "2026-06-30", "scheduled_time": "21:00", "taken": False, "period": "evening"},
        {"date": "2026-06-29", "scheduled_time": "09:00", "taken": True, "taken_time": "09:05", "period": "morning"},
        {"date": "2026-06-29", "scheduled_time": "21:00", "taken": False, "period": "evening"},
        {"date": "2026-06-28", "scheduled_time": "09:00", "taken": True, "taken_time": "09:40", "period": "morning"}
    ],
    "side_effect_reports": [
        {"reported_at": "2026-06-20T10:00:00Z", "symptom": "nausea", "severity": "moderate", "stopped_medication": False}
    ],
}

# Second patient - poor adherence (many missed doses)
SAMPLE_POOR_LOG = {
    "patient_id": "P-1002",
    "medication_name": "Amlodipine",
    "doses": [
        {"date": "2026-06-30", "scheduled_time": "09:00", "taken": False, "period": "morning"},
        {"date": "2026-06-30", "scheduled_time": "21:00", "taken": False, "period": "evening"},
        {"date": "2026-06-29", "scheduled_time": "09:00", "taken": True, "taken_time": "09:30", "period": "morning"},
        {"date": "2026-06-29", "scheduled_time": "21:00", "taken": False, "period": "evening"},
        {"date": "2026-06-28", "scheduled_time": "09:00", "taken": False, "period": "morning"}
    ],
    "side_effect_reports": [],
}

# Third patient - good adherence (all doses taken)
SAMPLE_GOOD_LOG = {
    "patient_id": "P-1003",
    "medication_name": "Lisinopril",
    "doses": [
        {"date": "2026-06-30", "scheduled_time": "09:00", "taken": True, "taken_time": "09:02", "period": "morning"},
        {"date": "2026-06-30", "scheduled_time": "21:00", "taken": True, "taken_time": "21:05", "period": "evening"},
        {"date": "2026-06-29", "scheduled_time": "09:00", "taken": True, "taken_time": "09:01", "period": "morning"},
        {"date": "2026-06-29", "scheduled_time": "21:00", "taken": True, "taken_time": "21:03", "period": "evening"},
        {"date": "2026-06-28", "scheduled_time": "09:00", "taken": True, "taken_time": "09:00", "period": "morning"}
    ],
    "side_effect_reports": [],
}

ASSISTANT_QUERY = {
    "patient_id": "P-1001",
    "question": "What should I do if I missed my evening dose?",
    "medication_name": "Metformin",
    "language": "en",
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _call(method: str, path: str, json: dict | None = None, root: bool = False) -> httpx.Response:
    base = BASE_URL if root else API
    with httpx.Client(timeout=30) as client:
        return client.request(method, f"{base}{path}", headers=HEADERS, json=json)


def _show(title: str, resp: httpx.Response) -> None:
    print("\n" + "=" * 70)
    print(f"{title}  [{resp.status_code}]")
    print("-" * 70)
    try:
        print(resp.json())
    except Exception:
        print(resp.text)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def main() -> None:
    print(f"Testing MediCrew API at {BASE_URL}\n")

    # 1. Health check
    _show("GET /health", _call("GET", "/health", root=True))

    # 2. Full adherence analysis (Behavior + Risk + Intervention)
    _show("POST /adherence/analyze", _call("POST", "/adherence/analyze", SAMPLE_LOG))

    # 3. Behavior-only
    _show("POST /adherence/behavior", _call("POST", "/adherence/behavior", SAMPLE_LOG))

    # 4. Risk-only
    _show("POST /adherence/risk", _call("POST", "/adherence/risk", SAMPLE_POOR_LOG))

    # 5. AI Health Assistant
    _show("POST /adherence/assistant/ask", _call("POST", "/adherence/assistant/ask", ASSISTANT_QUERY))

    # 6. Clinician report (multiple patients)
    _show(
        "POST /clinician/report",
        _call("POST", "/clinician/report", [SAMPLE_LOG, SAMPLE_POOR_LOG, SAMPLE_GOOD_LOG]),
    )

    print("\n" + "=" * 70)
    print("Done.")


if __name__ == "__main__":
    main()

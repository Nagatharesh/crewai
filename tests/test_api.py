from fastapi.testclient import TestClient

from app.main import app
from app.models.schemas import MedicationLog


def _client() -> TestClient:
    return TestClient(app)


def _log() -> MedicationLog:
    return MedicationLog.model_validate_json(open("app/data/sample_logs.json", encoding="utf-8").read())


def test_health():
    res = _client().get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_analyze_endpoint():
    res = _client().post("/api/v1/adherence/analyze", json=_log().model_dump(mode="json"))
    assert res.status_code == 200
    body = res.json()
    assert "risk" in body and "behavior" in body and "intervention" in body


def test_assistant_endpoint():
    payload = {"patient_id": "P-1", "question": "What if I miss a dose?", "medication_name": "Metformin"}
    res = _client().post("/api/v1/adherence/assistant/ask", json=payload)
    assert res.status_code == 200
    assert res.json()["answer"]


def test_clinician_endpoint():
    res = _client().post("/api/v1/clinician/report", json=[_log().model_dump(mode="json")])
    assert res.status_code == 200
    body = res.json()
    assert body["patient_count"] == 1

from app.models.schemas import MedicationLog
from app.services import pipeline


def _log(path: str = "app/data/sample_logs.json") -> MedicationLog:
    return MedicationLog.model_validate_json(open(path, encoding="utf-8").read())


def test_pipeline_runs():
    rep = pipeline.run_pipeline(_log())
    assert 0 <= rep.behavior.adherence_rate <= 100
    assert 0 <= rep.risk.risk_score <= 100
    assert rep.risk.risk_level.value in {"low", "moderate", "high"}
    assert rep.intervention.message
    assert rep.intervention.recommended_reminder_time


def test_behavior_patterns_detected():
    rep = pipeline.run_pipeline(_log())
    assert any("evening" in p.lower() for p in rep.behavior.detected_patterns)


def test_high_risk_triggers_caregiver():
    import json
    from app.models.schemas import MedicationDose
    from datetime import date, time, timedelta

    today = date(2026, 6, 30)
    doses = [
        MedicationDose(date=today - timedelta(days=i), scheduled_time=time(9, 0), taken=False)
        for i in range(20)
    ]
    log = MedicationLog(patient_id="X", medication_name="Drug", doses=doses)
    rep = pipeline.run_pipeline(log)
    assert rep.risk.risk_level.value == "high"
    assert rep.caregiver_alert is not None

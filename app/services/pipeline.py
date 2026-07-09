"""Orchestrates the three crews into a single adherence report.

Uses the CrewAI multi-agent crew when MEDICREW_USE_CREWAI=true, otherwise the
deterministic engines. In both modes the hard numbers come from the engines, so
results stay reproducible.
"""

from datetime import datetime, timezone

from app.config import settings
from app.crews.behavior_analysis import analyze_behavior
from app.crews.intervention import build_intervention
from app.crews.medicrew_crew import run_crewai_pipeline
from app.models.schemas import (
    AdherenceReport,
    BehaviorSummary,
    CaregiverAlert,
    MedicationLog,
    RiskPrediction,
)
from app.services.risk_model import predict_risk


def run_pipeline(log: MedicationLog) -> AdherenceReport:
    if settings.use_crewai:
        return run_crewai_pipeline(log)
    return _deterministic_report(log)


def _deterministic_report(log: MedicationLog) -> AdherenceReport:
    behavior = analyze_behavior(log, window_days=settings.analysis_window_days)
    risk = _to_risk(behavior)
    intervention = build_intervention(behavior, risk, log, settings.default_reminder_lead_minutes)
    caregiver_alert = _caregiver_alert(log.patient_id, risk) if risk.risk_level.value == "high" else None
    return AdherenceReport(
        patient_id=log.patient_id,
        medication_name=log.medication_name,
        generated_at=datetime.now(timezone.utc).isoformat(),
        analysis_window_days=settings.analysis_window_days,
        behavior=behavior,
        risk=risk,
        intervention=intervention,
        caregiver_alert=caregiver_alert,
    )


def behavior_only(log: MedicationLog) -> BehaviorSummary:
    return analyze_behavior(log, window_days=settings.analysis_window_days)


def risk_only(log: MedicationLog) -> RiskPrediction:
    return _to_risk(behavior_only(log))


def _to_risk(behavior: BehaviorSummary) -> RiskPrediction:
    result = predict_risk(behavior)
    return RiskPrediction(
        risk_score=result.score,
        risk_level=result.level,
        model_name=result.model_name,
        features=result.features,
        explanation=result.explanation,
    )


def _caregiver_alert(patient_id: str, risk: RiskPrediction) -> CaregiverAlert:
    return CaregiverAlert(
        patient_id=patient_id,
        risk_level=risk.risk_level,
        risk_score=risk.risk_score,
        message=(
            f"ALERT: Patient {patient_id} is at {risk.risk_level.value} adherence risk "
            f"(score {risk.risk_score}). Two missed reminders detected - please check in."
        ),
        triggered_at=datetime.now(timezone.utc).isoformat(),
    )

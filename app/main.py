"""MediSense AI - Adherence API.

Runs the multi-agent pipeline (Behavior Analysis -> Risk Prediction ->
Intervention) as a REST API and exposes the companion AI Health Assistant and
Clinician Dashboard endpoints. Recomputes from the supplied 30-day log on every
call, so it is safe to invoke daily with fresh smart-pill-bottle history.

Hardened with authentication, rate limiting, request-size limits, security
headers and PII-safe error handling via `app.security`.
"""

import datetime

from fastapi import Depends, FastAPI, HTTPException

from app.config import settings
from app.crews import health_assistant
from app.models.schemas import (
    AdherenceReport,
    BehaviorSummary,
    ClinicianReport,
    ClinicianPatientSummary,
    HealthAssistantQuery,
    HealthAssistantResponse,
    MedicationLog,
    RiskPrediction,
)
from app.security import add_rate_limit, setup_security, verify_api_key
from app.services import pipeline


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version=settings.api_version,
        description="MediSense AI: IoT medication adherence analysis, predictive risk, coaching and assistant API.",
    )

    setup_security(app)
    add_rate_limit(app)

    V = settings.api_version
    BASE = f"/api/{V}/adherence"
    Auth = Depends(verify_api_key)

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "service": settings.app_name,
            "risk_model": settings.risk_model,
            "crewai_enabled": settings.use_crewai,
            "auth_required": settings.auth_enabled,
        }

    @app.post(f"{BASE}/analyze", response_model=AdherenceReport, dependencies=[Auth])
    def analyze(log: MedicationLog) -> AdherenceReport:
        try:
            return pipeline.run_pipeline(log)
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(status_code=422, detail="Invalid medication log provided.")

    @app.post(f"{BASE}/behavior", response_model=BehaviorSummary, dependencies=[Auth])
    def behavior(log: MedicationLog) -> BehaviorSummary:
        return pipeline.behavior_only(log)

    @app.post(f"{BASE}/risk", response_model=RiskPrediction, dependencies=[Auth])
    def risk(log: MedicationLog) -> RiskPrediction:
        return pipeline.risk_only(log)

    @app.post(f"{BASE}/assistant/ask", response_model=HealthAssistantResponse, dependencies=[Auth])
    def assistant_ask(query: HealthAssistantQuery) -> HealthAssistantResponse:
        return health_assistant.ask(query)

    @app.post(f"/api/{V}/clinician/report", response_model=ClinicianReport, dependencies=[Auth])
    def clinician_report(logs: list[MedicationLog]) -> ClinicianReport:
        if len(logs) > settings.max_clinician_patients:
            raise HTTPException(
                status_code=422,
                detail=f"At most {settings.max_clinician_patients} patients per report.",
            )
        summaries: list[ClinicianPatientSummary] = []
        adherence_sum = 0.0
        high_risk = 0
        for log in logs:
            report = pipeline.run_pipeline(log)
            if report.risk.risk_level.value == "high":
                high_risk += 1
            adherence_sum += report.behavior.adherence_rate
            summaries.append(
                ClinicianPatientSummary(
                    patient_id=report.patient_id,
                    medication_name=report.medication_name,
                    adherence_rate=report.behavior.adherence_rate,
                    risk_score=report.risk.risk_score,
                    risk_level=report.risk.risk_level,
                    intentional_nonadherence_suspected=report.behavior.intentional_nonadherence_suspected,
                    top_risk_factor=report.risk.explanation[0] if report.risk.explanation else "None",
                )
            )
        return ClinicianReport(
            generated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            patient_count=len(summaries),
            high_risk_count=high_risk,
            average_adherence_rate=round(adherence_sum / len(summaries), 1) if summaries else 0.0,
            patients=summaries,
        )

    app.openapi_url = settings.openapi_url
    return app


app = create_app()

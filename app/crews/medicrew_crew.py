"""CrewAI orchestration for the three MediSense agents.

This is the multi-agent layer requested in the brief. Each crew member is a
role-based CrewAI Agent that uses a deterministic *engine* as a Tool (so the
hard numbers stay exact and testable) while the LLM produces the human-facing
narrative: behavior patterns, risk explanation, and the personalized nudge.

The Crew is optional (enabled via MEDICREW_USE_CREWAI=true). When disabled or
when CrewAI / an LLM key is unavailable, the pipeline transparently falls back
to the deterministic engines.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Optional

from app.config import settings
from app.crews.behavior_analysis import analyze_behavior
from app.crews.intervention import build_intervention
from app.models.schemas import (
    AdherenceReport,
    BehaviorSummary,
    CaregiverAlert,
    Intervention,
    MedicationLog,
    RiskPrediction,
)
from app.services.risk_model import predict_risk


def _build_base_report(log: MedicationLog) -> AdherenceReport:
    behavior = analyze_behavior(log, window_days=settings.analysis_window_days)
    risk_result = predict_risk(behavior)
    risk = RiskPrediction(
        risk_score=risk_result.score,
        risk_level=risk_result.level,
        model_name=risk_result.model_name,
        features=risk_result.features,
        explanation=risk_result.explanation,
    )
    intervention = build_intervention(behavior, risk, log, settings.default_reminder_lead_minutes)
    caregiver_alert = _caregiver_alert(log.patient_id, risk) if risk.risk_level == "high" else None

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


def run_crewai_pipeline(log: MedicationLog) -> AdherenceReport:
    """Run the CrewAI multi-agent crew and merge its narrative into the report."""
    base = _build_base_report(log)

    try:
        from crewai import Agent, Crew, Process, Task
        from crewai.tools import tool

        ctx = json.dumps(base.model_dump(), indent=2)

        @tool("Behavior analysis engine")
        def behavior_tool(_: str = "") -> str:
            """Compute adherence metrics and behavioral patterns from the log."""
            return analyze_behavior(log, settings.analysis_window_days).model_dump_json()

        @tool("Risk prediction engine")
        def risk_tool(_: str = "") -> str:
            """Predict the adherence risk score and level from behavior metrics."""
            b = analyze_behavior(log, settings.analysis_window_days)
            r = predict_risk(b)
            return RiskPrediction(
                risk_score=r.score, risk_level=r.level, model_name=r.model_name,
                features=r.features, explanation=r.explanation,
            ).model_dump_json()

        @tool("Intervention engine")
        def intervention_tool(_: str = "") -> str:
            """Recommend reminder time, channel and build the personalized message."""
            b = analyze_behavior(log, settings.analysis_window_days)
            r = predict_risk(b)
            risk_obj = RiskPrediction(
                risk_score=r.score, risk_level=r.level, model_name=r.model_name,
                features=r.features, explanation=r.explanation,
            )
            return build_intervention(b, risk_obj, log, settings.default_reminder_lead_minutes).model_dump_json()

        behavior_agent = Agent(
            role="Behavior Analysis Agent",
            goal="Detect medication-taking behavior patterns and extract features for the prediction model.",
            backstory=(
                "You are a clinical behavior analyst for MediSense AI. You read smart-pill-bottle "
                "IoT logs and surface adherence patterns such as evening misses, weekday delays and "
                "poor weekend adherence."
            ),
            tools=[behavior_tool],
            verbose=False,
            llm=_llm(),
        )
        risk_agent = Agent(
            role="Risk Prediction Agent",
            goal="Convert patient behavior into an explainable adherence risk score.",
            backstory=(
                "You are a predictive-modeling specialist. You turn behavioral features into a "
                "0-100 risk score with a plain-language explanation clinicians can act on."
            ),
            tools=[risk_tool],
            verbose=False,
            llm=_llm(),
        )
        coach_agent = Agent(
            role="Adherence Coach Agent",
            goal="Decide the best personalized intervention to improve adherence.",
            backstory=(
                "You are a empathetic adherence coach. You choose the right reminder channel "
                "(SMS / push / voice / caregiver) and write a warm, personalized nudge."
            ),
            tools=[intervention_tool],
            verbose=False,
            llm=_llm(),
        )

        t1 = Task(
            description=(
                f"Patient log context:\n{ctx}\n\nUse the behavior analysis engine, then write the "
                f"'detected_patterns' as a JSON list of short strings and a one-line 'behavior_summary'."
            ),
            expected_output='JSON: {"behavior_summary": str, "detected_patterns": [str]}',
            agent=behavior_agent,
        )
        t2 = Task(
            description=(
                f"Context:\n{ctx}\n\nUse the risk engine, then write 'explanation' as a JSON list of "
                f"short bullet reasons and a 'risk_rationale' string."
            ),
            expected_output='JSON: {"explanation": [str], "risk_rationale": str}',
            agent=risk_agent,
            context=[t1],
        )
        t3 = Task(
            description=(
                f"Context:\n{ctx}\n\nUse the intervention engine, then write 'message' (warm, "
                f"personalized), 'caregiver_alert' (string or null) and 'escalation' (JSON list)."
            ),
            expected_output='JSON: {"message": str, "caregiver_alert": str|null, "escalation": [str]}',
            agent=coach_agent,
            context=[t1, t2],
        )

        crew = Crew(
            agents=[behavior_agent, risk_agent, coach_agent],
            tasks=[t1, t2, t3],
            process=Process.sequential,
            verbose=False,
        )
        crew.kickoff()

        base.behavior.detected_patterns = _parse(t1.output.raw, "detected_patterns") or base.behavior.detected_patterns
        base.risk.explanation = _parse(t2.output.raw, "explanation") or base.risk.explanation
        coach = _parse_obj(t3.output.raw) or {}
        if isinstance(coach.get("message"), str):
            base.intervention.message = coach["message"]
        if isinstance(coach.get("escalation"), list):
            base.intervention.escalation = coach["escalation"]
        if coach.get("caregiver_alert"):
            base.caregiver_alert = base.caregiver_alert or _caregiver_alert(log.patient_id, base.risk)
            base.caregiver_alert.message = coach["caregiver_alert"]
    except Exception as exc:
        base.behavior.detected_patterns.append(f"[crewai-unavailable] using deterministic narrative ({exc.__class__.__name__})")

    return base


def _llm():
    from crewai import LLM

    return LLM(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        api_key=settings.llm_api_key or None,
    )


def _parse(raw: str, key: str) -> Optional[list]:
    obj = _parse_obj(raw)
    val = obj.get(key) if isinstance(obj, dict) else None
    return val if isinstance(val, list) else None


def _parse_obj(raw: str) -> Optional[dict]:
    if not raw:
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None

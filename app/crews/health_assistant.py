"""AI Healthcare Assistant.

Answers patient questions about their medication, provides education, and flags
reports that should be escalated to a clinician. Deterministic knowledge base by
default, with an optional CrewAI agent when MEDICREW_USE_CREWAI=true.
"""

from __future__ import annotations

import re

from app.config import settings
from app.models.schemas import HealthAssistantQuery, HealthAssistantResponse

_KB = {
    "side effect": (
        "Many medicines cause mild, temporary side effects (e.g. nausea, dizziness) that "
        "often improve after the first week. Do not stop your medication without speaking to "
        "your clinician, as sudden stops can be harmful."
    ),
    "missed": (
        "If you missed a dose, take it as soon as you remember unless it is almost time for "
        "your next dose - then skip the missed one. Never take a double dose."
    ),
    "when": (
        "Try to take your medicine at the same time every day. Linking it to a daily habit "
        "(like a meal) helps build a routine and improves adherence."
    ),
    "food": (
        "Some medicines should be taken with food, others on an empty stomach. Follow the "
        "instructions on your label; if unsure, ask your pharmacist."
    ),
    "why": (
        "Consistent dosing keeps the medicine at effective levels in your body, which is what "
        "controls your condition and prevents complications."
    ),
}


def _deterministic_answer(q: HealthAssistantQuery) -> HealthAssistantResponse:
    text = q.question.lower()
    hits = [body for key, body in _KB.items() if key in text]
    if hits:
        answer = " ".join(hits)
    else:
        answer = (
            f"I can help with questions about {q.medication_name or 'your medication'}, "
            "such as side effects, what to do if you miss a dose, timing, and food interactions. "
            "For anything urgent or severe, please contact your clinician."
        )

    escalate = bool(re.search(r"severe|chest pain|faint|swelling|breath|suicid", text))
    suggestions = [
        "Set a daily reminder in the MediSense app.",
        "Link your dose to a daily habit (meal/brush teeth).",
        "Report any side effect in the app so your care team can help.",
    ]
    if escalate:
        suggestions.insert(0, "Please contact your clinician or emergency services now.")
    return HealthAssistantResponse(answer=answer, suggestions=suggestions, escalate_to_clinician=escalate)


def ask(q: HealthAssistantQuery) -> HealthAssistantResponse:
    if settings.use_crewai:
        try:
            return _crewai_ask(q)
        except Exception:
            return _deterministic_answer(q)
    return _deterministic_answer(q)


def _crewai_ask(q: HealthAssistantQuery) -> HealthAssistantResponse:
    from crewai import Agent, Crew, Process, Task
    from crewai import LLM

    agent = Agent(
        role="AI Healthcare Assistant",
        goal="Answer patient medication questions simply and safely, and escalate when needed.",
        backstory=(
            "You are a friendly, multilingual medication assistant for MediSense AI. You explain "
            "medicine in plain language, never give a diagnosis, and always advise contacting a "
            "clinician for severe or urgent symptoms."
        ),
        verbose=False,
        llm=LLM(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            api_key=settings.llm_api_key or None,
        ),
    )
    task = Task(
        description=(
            f"Patient {q.patient_id} asks (in {q.language}): '{q.question}'. "
            f"Medication: {q.medication_name or 'unspecified'}. "
            "Reply clearly and safely. If symptoms are severe/urgent, say to contact a clinician now."
        ),
        expected_output="A short, empathetic answer in the patient's language.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
    out = crew.kickoff()
    return HealthAssistantResponse(
        answer=str(out),
        suggestions=[
            "Set a daily reminder in the MediSense app.",
            "Report any side effect in the app so your care team can help.",
        ],
        escalate_to_clinician=False,
    )

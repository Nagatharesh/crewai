"""Crew 3: Adherence Coach Agent.

Selects the best reminder time, channel, and a personalized message from the
risk score and behavior summary.
"""

from datetime import datetime, time, timedelta

from app.models.domain import ReminderMethod, RiskLevel
from app.models.schemas import BehaviorSummary, Intervention, RiskPrediction


def _typical_dose_time(behavior: BehaviorSummary, log) -> time:
    taken = [d for d in log.doses if d.taken]
    if not taken:
        return time(9, 0)
    times = [datetime.combine(d.date, d.scheduled_time) for d in taken]
    avg_seconds = sum(t.hour * 3600 + t.minute * 60 for t in times) / len(times)
    h, rem = divmod(int(avg_seconds), 3600)
    m = rem // 60
    return time(h, m)


def _reminder_time(scheduled: time, lead: int) -> time:
    dt = datetime.combine(datetime.today(), scheduled) - timedelta(minutes=lead)
    return dt.time()


def _method_for(level: RiskLevel, behavior: BehaviorSummary) -> ReminderMethod:
    if level == RiskLevel.HIGH:
        return ReminderMethod.VOICE
    if level == RiskLevel.MODERATE:
        return ReminderMethod.PUSH
    return ReminderMethod.SMS


def _escalation(level: RiskLevel) -> list[str]:
    if level == RiskLevel.HIGH:
        return [
            "Send voice reminder at scheduled time.",
            "Fallback to SMS if the voice call is ignored.",
            "Alert caregiver after 2 consecutive missed reminders.",
        ]
    if level == RiskLevel.MODERATE:
        return [
            "Send push reminder at scheduled time.",
            "Fallback to SMS if not acknowledged within 30 minutes.",
        ]
    return ["Send a single SMS reminder at scheduled time."]


def _period_label(scheduled: time) -> str:
    h = scheduled.hour
    if h < 11:
        return "morning"
    if h < 16:
        return "afternoon"
    if h < 21:
        return "evening"
    return "night"


def build_intervention(
    behavior: BehaviorSummary,
    risk: RiskPrediction,
    log,
    lead_minutes: int = 20,
) -> Intervention:
    scheduled = _typical_dose_time(behavior, log)
    reminder = _reminder_time(scheduled, lead_minutes)
    method = _method_for(risk.risk_level, behavior)

    period = _period_label(scheduled)
    greeting = "Good morning!" if period == "morning" else (
        "Good afternoon!" if period == "afternoon" else "Good evening!"
    )
    tail = ""
    if behavior.evening_miss_rate and behavior.evening_miss_rate >= 40:
        tail = " You've been missing evening doses lately, so an earlier nudge should help."
    elif risk.risk_level == RiskLevel.HIGH:
        tail = " This is important for keeping your treatment on track."

    message = (
        f"{greeting} You usually take your {behavior.medication_name} in the {period}. "
        f"Don't forget today's dose{tail}"
    ).strip()

    return Intervention(
        scheduled_time=scheduled,
        recommended_reminder_time=reminder,
        reminder_method=method,
        escalation=_escalation(risk.risk_level),
        message=message,
    )

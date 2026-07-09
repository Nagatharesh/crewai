"""Crew 1: Behavior Analysis Agent.

Turns raw medication logs into adherence metrics and behavioral patterns.
Pure, deterministic computation (no ML) so it can run on every request.
"""

from datetime import datetime, timedelta

from app.models.domain import DosePeriod
from app.models.schemas import BehaviorSummary, MedicationDose, MedicationLog


def _combine(dose: MedicationDose) -> datetime:
    taken = dose.taken_time or dose.scheduled_time
    return datetime.combine(dose.date, taken)


def _delay_minutes(dose: MedicationDose) -> float:
    if not dose.taken or dose.taken_time is None:
        return 0.0
    delta = datetime.combine(dose.date, dose.taken_time) - datetime.combine(
        dose.date, dose.scheduled_time
    )
    return delta.total_seconds() / 60.0


def _max_consecutive(doses: list[MedicationDose]) -> tuple[int, int]:
    ordered = sorted(doses, key=_combine)
    best = cur = 0
    tail = 0
    for d in ordered:
        if not d.taken:
            cur += 1
            tail += 1
            best = max(best, cur)
        else:
            cur = 0
    return best, tail


def analyze_behavior(log: MedicationLog, window_days: int = 30) -> BehaviorSummary:
    doses = log.doses
    if window_days:
        cutoff = (max(d.date for d in doses) - timedelta(days=window_days - 1))
        doses = [d for d in doses if d.date >= cutoff]

    total = len(doses)
    taken = [d for d in doses if d.taken]
    missed = [d for d in doses if not d.taken]

    adherence_rate = round(100.0 * len(taken) / total, 1) if total else 0.0
    avg_delay = round(sum(_delay_minutes(d) for d in taken) / len(taken), 1) if taken else 0.0
    max_cons, cur_cons = _max_consecutive(doses)

    weekday = [d for d in doses if d.date.weekday() < 5]
    weekend = [d for d in doses if d.date.weekday() >= 5]
    weekday_adh = _rate(weekday)
    weekend_adh = _rate(weekend)

    evening = [d for d in doses if d.resolved_period() == DosePeriod.EVENING]
    evening_miss = round(100.0 * sum(1 for d in evening if not d.taken) / len(evening), 1) if evening else None

    patterns = _detect_patterns(
        missed=missed,
        avg_delay=avg_delay,
        weekday=weekday,
        weekend=weekend,
        weekday_adh=weekday_adh,
        weekend_adh=weekend_adh,
        evening=evening,
        evening_miss=evening_miss,
        max_cons=max_cons,
        adherence_rate=adherence_rate,
    )

    side_effects = log.side_effect_reports
    intentional = any(r.stopped_medication for r in side_effects) or (
        len(side_effects) >= 2
        and any(r.severity.value in ("moderate", "severe") for r in side_effects)
    )
    if intentional:
        patterns.append(
            "Intentional non-adherence suspected (patient reported stopping/ed severe side effects)."
        )

    return BehaviorSummary(
        patient_id=log.patient_id,
        medication_name=log.medication_name,
        total_doses=total,
        taken_doses=len(taken),
        missed_doses=len(missed),
        adherence_rate=adherence_rate,
        average_delay_minutes=avg_delay,
        max_consecutive_misses=max_cons,
        current_consecutive_misses=cur_cons,
        weekday_adherence_rate=weekday_adh,
        weekend_adherence_rate=weekend_adh,
        evening_miss_rate=evening_miss,
        side_effect_reports_count=len(side_effects),
        intentional_nonadherence_suspected=intentional,
        detected_patterns=patterns,
    )


def _rate(group: list[MedicationDose]) -> float | None:
    if not group:
        return None
    return round(100.0 * sum(1 for d in group if d.taken) / len(group), 1)


def _weekday_delay(group: list[MedicationDose]) -> float:
    taken = [d for d in group if d.taken]
    if not taken:
        return 0.0
    return sum(_delay_minutes(d) for d in taken) / len(taken)


def _detect_patterns(
    missed: list[MedicationDose],
    avg_delay: float,
    weekday: list[MedicationDose],
    weekend: list[MedicationDose],
    weekday_adh: float | None,
    weekend_adh: float | None,
    evening: list[MedicationDose],
    evening_miss: float | None,
    max_cons: int,
    adherence_rate: float,
) -> list[str]:
    patterns: list[str] = []

    if adherence_rate < 80:
        patterns.append(f"Low overall adherence ({adherence_rate}%).")

    if evening and evening_miss is not None and evening_miss >= 40:
        patterns.append(f"Frequently misses evening doses ({evening_miss}% of evening doses missed).")

    wd_delay = _weekday_delay(weekday)
    we_delay = _weekday_delay(weekend)
    if wd_delay >= 20 and wd_delay > we_delay + 5:
        patterns.append(f"Delays medication on weekdays (avg {wd_delay:.0f} min late).")

    if weekday_adh is not None and weekend_adh is not None and weekend_adh < weekday_adh - 10:
        patterns.append(
            f"Poor weekend adherence ({weekend_adh}% vs {weekday_adh}% on weekdays)."
        )

    if max_cons >= 3:
        patterns.append(f"Has consecutive missed-dose streaks (up to {max_cons} in a row).")

    if not patterns:
        patterns.append("No significant adherence risk patterns detected.")
    return patterns

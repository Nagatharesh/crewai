"""Generate a realistic 30-day sample medication log for demos/tests.

Run:  python scripts/generate_sample.py  > app/data/sample_logs.json
"""

import json
from datetime import date, datetime, time, timedelta


def generate(patient_id: str = "P-1001", medication: str = "Metformin") -> dict:
    today = date(2026, 6, 30)
    start = today - timedelta(days=29)
    doses = []
    rng = __import__("random").Random(7)

    for offset in range(30):
        d = start + timedelta(days=offset)
        is_weekend = d.weekday() >= 5

        for sched, period in [(time(9, 0), "morning"), (time(21, 0), "evening")]:
            taken = True
            delay = rng.uniform(-5, 15)
            if period == "evening" and rng.random() < 0.45:
                taken = False
            elif is_weekend and rng.random() < 0.35:
                taken = False
            elif period == "morning" and d.weekday() < 5 and rng.random() < 0.10:
                delay = rng.uniform(20, 55)
            elif rng.random() < 0.05:
                taken = False

            taken_time = None
            if taken:
                base = datetime.combine(d, sched) + timedelta(minutes=delay)
                taken_time = base.time()

            doses.append({
                "date": d.isoformat(),
                "scheduled_time": sched.strftime("%H:%M"),
                "taken": taken,
                "taken_time": taken_time.strftime("%H:%M") if taken_time else None,
                "period": period,
            })

    return {"patient_id": patient_id, "medication_name": medication, "doses": doses}


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(generate(), indent=2))

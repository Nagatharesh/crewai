"""Request and response schemas for the adherence API."""

from datetime import date, time
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from app.models.domain import (
    DosePeriod,
    ReminderMethod,
    RiskLevel,
    SideEffectSeverity,
)


class MedicationDose(BaseModel):
    """A single scheduled dose event in the patient's history."""

    model_config = ConfigDict(extra="ignore")

    date: date
    scheduled_time: time
    taken: bool
    taken_time: Optional[time] = None
    period: Optional[DosePeriod] = None

    def resolved_period(self) -> DosePeriod:
        if self.period is not None:
            return self.period
        hour = self.scheduled_time.hour
        if hour < 11:
            return DosePeriod.MORNING
        if hour < 16:
            return DosePeriod.AFTERNOON
        if hour < 21:
            return DosePeriod.EVENING
        return DosePeriod.NIGHT


class MedicationLog(BaseModel):
    """Last 30 days of medication history for one patient / medication.

    Mirrors the payload emitted by the MediSense smart pill bottle IoT sensor:
    each bottle-open event becomes a `MedicationDose` with an accurate timestamp.
    """

    model_config = ConfigDict(extra="ignore")

    patient_id: str = Field(..., min_length=1, max_length=64)
    medication_name: str = Field(..., min_length=1, max_length=128)
    doses: list[MedicationDose] = Field(..., min_length=1, max_length=1000)
    side_effect_reports: list["SideEffectReport"] = Field(default_factory=list, max_length=100)


class SideEffectReport(BaseModel):
    """Patient-reported side effect used to flag intentional vs unintentional non-adherence."""

    model_config = ConfigDict(extra="ignore")

    reported_at: str = Field(..., max_length=64)
    symptom: str = Field(..., min_length=1, max_length=200)
    severity: SideEffectSeverity = SideEffectSeverity.MILD
    stopped_medication: bool = False
    note: Optional[str] = Field(default=None, max_length=500)


class BehaviorSummary(BaseModel):
    patient_id: str
    medication_name: str
    total_doses: int
    taken_doses: int
    missed_doses: int
    adherence_rate: float = Field(..., description="Percentage 0-100")
    average_delay_minutes: float
    max_consecutive_misses: int
    current_consecutive_misses: int
    weekday_adherence_rate: Optional[float] = None
    weekend_adherence_rate: Optional[float] = None
    evening_miss_rate: Optional[float] = None
    side_effect_reports_count: int = 0
    intentional_nonadherence_suspected: bool = False
    detected_patterns: list[str] = Field(default_factory=list)


class RiskFeatures(BaseModel):
    adherence_rate: float
    missed_doses: int
    average_delay_minutes: float
    max_consecutive_misses: int
    weekend_gap: float
    evening_miss_rate: float


class RiskPrediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    risk_score: float = Field(..., description="0-100")
    risk_level: RiskLevel
    model_name: str
    features: RiskFeatures
    explanation: list[str]


class Intervention(BaseModel):
    scheduled_time: time
    recommended_reminder_time: time
    reminder_method: ReminderMethod
    escalation: list[str] = Field(default_factory=list)
    message: str
    caregiver_alert: Optional[str] = None


class CaregiverAlert(BaseModel):
    patient_id: str
    risk_level: RiskLevel
    risk_score: float
    message: str
    triggered_at: str


class HealthAssistantQuery(BaseModel):
    patient_id: str = Field(..., min_length=1, max_length=64)
    question: str = Field(..., min_length=1, max_length=1000)
    medication_name: Optional[str] = Field(default=None, max_length=128)
    language: str = Field(default="en", max_length=10)


class HealthAssistantResponse(BaseModel):
    answer: str
    suggestions: list[str] = Field(default_factory=list)
    escalate_to_clinician: bool = False


class ClinicianPatientSummary(BaseModel):
    patient_id: str
    medication_name: str
    adherence_rate: float
    risk_score: float
    risk_level: RiskLevel
    intentional_nonadherence_suspected: bool
    top_risk_factor: str


class ClinicianReport(BaseModel):
    generated_at: str
    patient_count: int
    high_risk_count: int
    average_adherence_rate: float
    patients: list[ClinicianPatientSummary]


class AdherenceReport(BaseModel):
    patient_id: str
    medication_name: str
    generated_at: str
    analysis_window_days: int
    behavior: BehaviorSummary
    risk: RiskPrediction
    intervention: Intervention
    caregiver_alert: Optional[CaregiverAlert] = None

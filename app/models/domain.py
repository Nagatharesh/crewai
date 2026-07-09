"""Domain enums shared across all crews."""

from enum import Enum


class DosePeriod(str, Enum):
    MORNING = "morning"
    AFTERNOON = "afternoon"
    EVENING = "evening"
    NIGHT = "night"


class RiskLevel(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


class ReminderMethod(str, Enum):
    SMS = "sms"
    VOICE = "voice"
    PUSH = "push"
    CAREGIVER_ALERT = "caregiver_alert"


class SideEffectSeverity(str, Enum):
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"

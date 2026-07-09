"""Application configuration loaded from environment / .env."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MEDICREW_", env_file=".env", extra="ignore")

    app_name: str = "MediCrew Adherence API"
    api_version: str = "v1"
    analysis_window_days: int = 30
    risk_model: str = "auto"
    risk_model_path: str = "app/data/risk_model.json"
    default_reminder_lead_minutes: int = 20
    use_crewai: bool = False
    llm_provider: str = "gemini"
    llm_model: str = "gemini/gemini-2.5-flash"
    llm_temperature: float = 0.3
    gemini_api_key: str = ""

    # ------------------------------------------------------------------ #
    # Protection / production hardening
    # ------------------------------------------------------------------ #
    # When set, every non-health endpoint requires this key via the
    # `X-API-Key` header (or `Authorization: Bearer <key>`).
    api_key: str = ""
    # Comma-separated list of allowed CORS origins. Use "*" for any (dev only).
    allowed_origins: str = "*"
    # Maximum incoming request body in bytes (DoS / memory protection).
    max_request_bytes: int = 1_000_000
    # Rate limit: max requests per client IP per `rate_limit_window_seconds`.
    rate_limit_per_window: int = 120
    rate_limit_window_seconds: int = 60
    # Reject requests whose Host header is not in this comma-separated list
    # (leave empty to allow any host).
    trusted_hosts: str = ""
    enable_security_headers: bool = True
    # Hash used to redact patient identifiers in logs (change per deployment).
    log_salt: str = "medicrew"
    # Maximum accepted payload sizes for the core schemas (abuse protection).
    max_doses_per_log: int = 1000
    max_side_effects_per_log: int = 100
    max_clinician_patients: int = 500

    @property
    def llm_api_key(self) -> str:
        if self.gemini_api_key:
            return self.gemini_api_key
        import os

        return os.getenv("GEMINI_API_KEY", "")

    @property
    def openapi_url(self) -> str:
        return f"/api/{self.api_version}/openapi.json"

    @property
    def allowed_origin_list(self) -> list[str]:
        raw = [o.strip() for o in self.allowed_origins.split(",") if o.strip()]
        return raw or ["*"]

    @property
    def trusted_host_list(self) -> list[str]:
        return [h.strip() for h in self.trusted_hosts.split(",") if h.strip()]

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

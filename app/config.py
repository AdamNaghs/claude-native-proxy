import os
from dataclasses import dataclass, field


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name) or default)


@dataclass(frozen=True)
class Settings:
    api_key: str = field(default_factory=lambda: os.environ.get("API_KEY", ""))
    port: int = field(default_factory=lambda: _int("PORT", 8000))
    models: tuple[str, ...] = field(default_factory=lambda: tuple(
        m.strip() for m in os.environ.get(
            "MODELS", "claude-fable-5-2,claude-opus-5-6,claude-sonnet-5-6,claude-haiku-5-5,claude-opus-5-5,claude-sonnet-5-5").split(",")
        if m.strip()))
    default_model: str = field(default_factory=lambda: os.environ.get("DEFAULT_MODEL", "claude-sonnet-5-6"))
    request_timeout: int = field(default_factory=lambda: _int("REQUEST_TIMEOUT_SECONDS", 600))
    idle_timeout: int = field(default_factory=lambda: _int("IDLE_TIMEOUT_SECONDS", 120))
    pending_ttl: int = field(default_factory=lambda: _int("PENDING_TTL_SECONDS", 600))
    max_pending: int = field(default_factory=lambda: _int("MAX_PENDING_SESSIONS", 32))
    max_concurrent: int = field(default_factory=lambda: _int("MAX_CONCURRENT_REQUESTS", 8))
    log_level: str = field(default_factory=lambda: os.environ.get("LOG_LEVEL", "INFO").upper())


settings = Settings()

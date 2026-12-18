"""Centralized configuration for the CodePal Translator pipeline."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:8501",
    "http://127.0.0.1:8501",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
)


def _get_bool(env_key: str, default: bool) -> bool:
    val = os.getenv(env_key)
    if val is None:
        return default
    return val.strip().strip("\"'").lower() in {"1", "true", "yes", "on"}


def _get_int(env_key: str, default: int, min_val: int = 1) -> int:
    val = os.getenv(env_key)
    if val is None or not val.strip():
        return default
    try:
        parsed = int(val.strip().strip("\"'"))
        return max(min_val, parsed)
    except ValueError:
        return default


def _get_float(env_key: str, default: float, min_val: float = 0.0) -> float:
    val = os.getenv(env_key)
    if val is None or not val.strip():
        return default
    try:
        parsed = float(val.strip().strip("\"'"))
        return max(min_val, parsed)
    except ValueError:
        return default


def _parse_cors_origins(
    env_key: str = "CODEPAL_CORS_ORIGINS",
    default: tuple[str, ...] = DEFAULT_CORS_ORIGINS,
) -> list[str]:
    """
    Parse CORS origins safely from environment variables.
    Supports comma-separated strings, JSON arrays, wildcard '*',
    and strips accidental quotes or trailing slashes.
    """
    raw = os.getenv(env_key)
    if raw is None or not raw.strip():
        return list(default)

    cleaned_raw = raw.strip()
    if cleaned_raw.startswith("[") and cleaned_raw.endswith("]"):
        try:
            parsed_list = json.loads(cleaned_raw)
            if isinstance(parsed_list, list):
                items = [str(item) for item in parsed_list]
            else:
                items = cleaned_raw.split(",")
        except json.JSONDecodeError:
            items = cleaned_raw.strip("[]").split(",")
    else:
        items = cleaned_raw.split(",")

    origins: list[str] = []
    for item in items:
        token = item.strip().strip("\"'").strip()
        if not token:
            continue
        if token == "*":
            return ["*"]
        token = token.rstrip("/")
        if token.startswith(("http://", "https://")) and token not in origins:
            origins.append(token)

    return origins if origins else list(default)


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from environment variables."""

    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip().rstrip("/")
    )
    translator_model: str = field(
        default_factory=lambda: os.getenv("CODEPAL_TRANSLATOR_MODEL", "rosetta-translator").strip()
    )
    explainer_model: str = field(
        default_factory=lambda: os.getenv("CODEPAL_EXPLAINER_MODEL", "llama3.2:3b").strip()
    )
    translator_temperature: float = field(
        default_factory=lambda: _get_float("CODEPAL_TRANSLATOR_TEMP", 0.0, min_val=0.0)
    )
    explainer_temperature: float = field(
        default_factory=lambda: _get_float("CODEPAL_EXPLAINER_TEMP", 0.2, min_val=0.0)
    )
    max_tokens_translation: int = field(
        default_factory=lambda: _get_int("CODEPAL_MAX_TOKENS_TRANSLATION", 1024, min_val=64)
    )
    max_tokens_explanation: int = field(
        default_factory=lambda: _get_int("CODEPAL_MAX_TOKENS_EXPLANATION", 768, min_val=64)
    )
    max_tokens_explanation_short: int = field(
        default_factory=lambda: _get_int("CODEPAL_MAX_TOKENS_EXPLANATION_SHORT", 160, min_val=32)
    )
    default_explanation_mode: str = field(
        default_factory=lambda: os.getenv("CODEPAL_DEFAULT_EXPLANATION_MODE", "detailed").strip().lower()
    )
    max_input_chars: int = field(
        default_factory=lambda: _get_int("CODEPAL_MAX_INPUT_CHARS", 15000, min_val=100)
    )
    max_input_lines: int = field(
        default_factory=lambda: _get_int("CODEPAL_MAX_INPUT_LINES", 500, min_val=10)
    )
    javac_timeout_sec: int = field(
        default_factory=lambda: _get_int("CODEPAL_JAVAC_TIMEOUT_SEC", 15, min_val=1)
    )
    javac_max_heap_mb: int = field(
        default_factory=lambda: _get_int("CODEPAL_JAVAC_MAX_HEAP_MB", 128, min_val=32)
    )
    max_concurrent_requests: int = field(
        default_factory=lambda: _get_int("CODEPAL_MAX_CONCURRENCY", 2, min_val=1)
    )
    max_concurrent_javac: int = field(
        default_factory=lambda: _get_int("CODEPAL_MAX_JAVAC_CONCURRENCY", 4, min_val=1)
    )
    ollama_keep_alive: str = field(
        default_factory=lambda: os.getenv("CODEPAL_OLLAMA_KEEP_ALIVE", "10m").strip()
    )
    enable_cache: bool = field(
        default_factory=lambda: _get_bool("CODEPAL_ENABLE_CACHE", True)
    )
    strict_training_prompt: bool = field(
        default_factory=lambda: _get_bool("CODEPAL_STRICT_TRAINING_PROMPT", True)
    )
    enable_fallback_translator: bool = field(
        default_factory=lambda: _get_bool("CODEPAL_ENABLE_FALLBACK_TRANSLATOR", True)
    )
    cors_origins: list[str] = field(default_factory=_parse_cors_origins)
    api_host: str = field(
        default_factory=lambda: os.getenv("CODEPAL_API_HOST", "127.0.0.1").strip()
    )
    api_port: int = field(
        default_factory=lambda: _get_int("CODEPAL_API_PORT", 8000, min_val=1)
    )


settings = Settings()


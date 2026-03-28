from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass
import tomllib

from dotenv import load_dotenv

load_dotenv()

_SECRETS_CACHE: dict[str, str] | None = None


def _load_streamlit_secrets() -> dict[str, str]:
    global _SECRETS_CACHE
    if _SECRETS_CACHE is not None:
        return _SECRETS_CACHE

    secrets_path = Path.cwd() / ".streamlit" / "secrets.toml"
    if not secrets_path.exists():
        _SECRETS_CACHE = {}
        return _SECRETS_CACHE

    with secrets_path.open("rb") as file:
        raw = tomllib.load(file)

    _SECRETS_CACHE = {key: str(value) for key, value in raw.items()}
    return _SECRETS_CACHE


def _get_setting(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is not None and str(value).strip():
        return value

    secrets = _load_streamlit_secrets()
    secret_value = secrets.get(name)
    if secret_value is not None and str(secret_value).strip():
        return secret_value

    return default


@dataclass(frozen=True)
class AppConfig:
    """Runtime configuration loaded from environment variables."""

    ai_provider: str
    openai_api_key: str | None
    openai_model: str
    euri_api_key: str | None
    euri_model: str
    max_upload_size_mb: int
    sample_rows: int


def load_config() -> AppConfig:
    return AppConfig(
        ai_provider=_get_setting("AI_PROVIDER", "auto") or "auto",
        openai_api_key=_get_setting("OPENAI_API_KEY"),
        openai_model=_get_setting("OPENAI_MODEL", "gpt-4o-mini") or "gpt-4o-mini",
        euri_api_key=_get_setting("EURI_API_KEY"),
        euri_model=_get_setting("EURI_MODEL", "gpt-4.1-nano") or "gpt-4.1-nano",
        max_upload_size_mb=int(_get_setting("MAX_UPLOAD_SIZE_MB", "50") or "50"),
        sample_rows=int(_get_setting("SAMPLE_ROWS", "10") or "10"),
    )

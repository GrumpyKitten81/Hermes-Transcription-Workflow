"""Environment loading and safe diagnostic representations."""

from pathlib import Path

from dotenv import load_dotenv

from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

_SECRET_ENV_NAMES = frozenset({"OPENAI_API_KEY", "LOCAL_MODEL_API_KEY", "MAIL_APP_PASSWORD"})


def secret_value(name: str, *, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str:
    """Resolve a credential from the invocation snapshot without registering global state."""
    return settings.get(name, "").strip()


def load_environment(*, termux: bool = False) -> None:
    """Load from cwd: process environment, then .env.termux, then .env."""
    root = Path.cwd()
    if termux:
        load_dotenv(root / ".env.termux", override=False)
    load_dotenv(root / ".env", override=False)


def require_drive_destination(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> None:
    """Require an explicit Drive remote and base directory."""
    for name in ("GDRIVE_REMOTE", "GDRIVE_BASE_DIR"):
        if not settings.get(name, "").strip():
            raise ValueError(f"set {name} explicitly for Drive upload.")


def redact_secrets(text: str, *, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str:
    """Remove configured credentials from diagnostic text."""
    for name in set(_SECRET_ENV_NAMES) | {
        k
        for k in settings
        if any(word in k.upper() for word in ("KEY", "TOKEN", "PASSWORD", "SECRET"))
    }:
        value = settings.get(name, "")
        if value:
            text = text.replace(value, "[redacted]")
    return text


def capture_settings() -> RuntimeSettings:
    """Snapshot process inputs at a CLI/worker boundary."""
    import os

    return RuntimeSettings(dict(os.environ))

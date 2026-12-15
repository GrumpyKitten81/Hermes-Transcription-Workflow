"""Llm options."""

from __future__ import annotations

import json
from typing import Any

from audioanalysis.core.llm import (
    DEFAULT_LOCAL_MODEL_MIN_CONTEXT_LENGTH,
    DEFAULT_LOCAL_MODEL_TIMEOUT_SECONDS,
    DEFAULT_LOCAL_WORKER_PROBE_TIMEOUT_SECONDS,
    VALID_REASONING_EFFORTS,
    LocalModelError,
)
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

LOCAL_MODEL_EFFECTIVE_CONTEXT_LENGTH_ENV = "LOCAL_MODEL_EFFECTIVE_CONTEXT_LENGTH"


def uses_lm_studio_reasoning(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> bool:
    """Legacy settings-only calls infer compatibility from the text endpoint, never ASR."""
    from urllib.parse import urlsplit

    endpoint = urlsplit(settings.get("LOCAL_MODEL_BASE_URL", "http://127.0.0.1:1234/v1"))
    return endpoint.port in {1234, 12400}


def worker_label(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str:
    return "konfigurierter Analyse-Worker"


def worker_recovery_hint() -> str:
    return (
        "Prüfe, ob der konfigurierte LLM-Server erreichbar und das Modell geladen ist. "
        "Prüfe Endpunkt und Run-Profil mit: audioanalysis doctor"
    )


def local_model_name(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str:
    return settings.get("LOCAL_MODEL_NAME", "gemma-4-26B-a4b")


def local_model_timeout(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float:
    if settings.get("LOCAL_MODEL_TIMEOUT"):
        return float(settings["LOCAL_MODEL_TIMEOUT"])
    return float(DEFAULT_LOCAL_MODEL_TIMEOUT_SECONDS)


def local_worker_probe_timeout(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float:
    configured = settings.get("LOCAL_WORKER_PROBE_TIMEOUT", "").strip()
    if configured:
        return float(configured)
    return DEFAULT_LOCAL_WORKER_PROBE_TIMEOUT_SECONDS


def local_model_temperature(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float | None:
    configured = settings.get("LOCAL_MODEL_TEMPERATURE", "").strip()
    if not configured:
        return None
    try:
        return float(configured)
    except ValueError as exc:
        raise LocalModelError("LOCAL_MODEL_TEMPERATURE must be a number.") from exc


def local_model_extra_body(
    *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> dict[str, Any] | None:
    chat_template_kwargs = settings.get("LOCAL_MODEL_CHAT_TEMPLATE_KWARGS", "").strip()
    if not chat_template_kwargs:
        return None

    try:
        parsed = json.loads(chat_template_kwargs)
    except json.JSONDecodeError as exc:
        raise LocalModelError("LOCAL_MODEL_CHAT_TEMPLATE_KWARGS must be valid JSON.") from exc
    if not isinstance(parsed, dict):
        raise LocalModelError("LOCAL_MODEL_CHAT_TEMPLATE_KWARGS must be a JSON object.")
    return {"chat_template_kwargs": parsed}


def local_model_min_context_length(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    configured = settings.get("LOCAL_MODEL_MIN_CONTEXT_LENGTH", "").strip()
    if configured:
        return int(configured)
    return DEFAULT_LOCAL_MODEL_MIN_CONTEXT_LENGTH


def validate_context_length(context_length: int) -> int:
    """Validate a verified context length without changing invocation settings."""
    resolved = max(1, int(context_length))
    return resolved


def local_model_effective_context_length(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    """Context length used for chunk sizing (may exceed the configured minimum)."""
    configured = settings.get(LOCAL_MODEL_EFFECTIVE_CONTEXT_LENGTH_ENV, "").strip()
    if configured:
        return max(int(configured), local_model_min_context_length(settings=settings))
    return local_model_min_context_length(settings=settings)


def should_skip_context_length_check(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> bool:
    return settings.get("LOCAL_MODEL_SKIP_CONTEXT_CHECK", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def lm_studio_server_root(
    base_url: str | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> str:
    configured = (
        base_url or settings.get("LOCAL_MODEL_BASE_URL", "http://127.0.0.1:1234/v1")
    ).rstrip("/")
    if configured.endswith("/v1"):
        return configured[:-3]
    return configured


def normalize_model_identifier(name: str) -> str:
    normalized = name.strip().lower().replace("_", "-")
    if "/" in normalized:
        normalized = normalized.rsplit("/", 1)[-1]
    return normalized


def model_identifiers_match(configured: str, candidate: str) -> bool:
    if not configured or not candidate:
        return False
    configured_id = normalize_model_identifier(configured)
    candidate_id = normalize_model_identifier(candidate)
    return (
        configured_id == candidate_id
        or configured_id in candidate_id
        or candidate_id in configured_id
    )


def local_reasoning_effort(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str | None:
    configured = settings.get("LOCAL_MODEL_REASONING_EFFORT", "medium").strip().lower()
    if not configured or configured == "none":
        return None
    if configured not in VALID_REASONING_EFFORTS:
        raise LocalModelError(
            "LOCAL_MODEL_REASONING_EFFORT must be one of: none, low, medium, high."
        )
    return configured


def model_uses_qwen_reasoning_effort(model_name: str) -> bool:
    """Return True for Qwen models that reject LM Studio reasoning level 'off'."""
    normalized = normalize_model_identifier(model_name)
    return "qwen" in normalized


def lm_studio_disabled_reasoning_effort(model_name: str) -> str:
    """Lowest supported reasoning level when thinking should be minimized."""
    if model_uses_qwen_reasoning_effort(model_name):
        return "low"
    return "none"


def resolve_api_reasoning_effort(
    configured: str | None,
    *,
    model_name: str | None = None,
    provider: str | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> str | None:
    """Map internal reasoning config to the API payload.

    LM Studio models such as Gemma 4 may enable thinking by default unless
    reasoning_effort is explicitly set to \"none\". Qwen models reject \"off\"
    and only accept xhigh, medium, or low; \"none\" is mapped to \"low\" for
    those models. MLX workers use chat_template_kwargs instead and should
    omit the parameter.
    """
    resolved_model = model_name or local_model_name(settings=settings)
    explicit_disable = (
        provider == "lm_studio"
        if provider is not None
        else uses_lm_studio_reasoning(settings=settings)
    )

    if configured is not None:
        if configured == "none":
            if explicit_disable:
                return lm_studio_disabled_reasoning_effort(resolved_model)
            return None
        return configured

    if explicit_disable:
        env_value = settings.get("LOCAL_MODEL_REASONING_EFFORT", "medium").strip().lower()
        if not env_value or env_value == "none":
            return lm_studio_disabled_reasoning_effort(resolved_model)
    return None

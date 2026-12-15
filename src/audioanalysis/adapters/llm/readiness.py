"""Readiness."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

from audioanalysis.adapters.llm.completion import (
    build_llm_diagnostics,
    extract_assistant_content,
    wrap_local_model_request_error,
)
from audioanalysis.core.diagnostics import diagnostic_url
from audioanalysis.core.llm import (
    LocalModelError,
)
from audioanalysis.core.llm_options import (
    local_model_extra_body,
    local_model_name,
    local_model_temperature,
    local_worker_probe_timeout,
    resolve_api_reasoning_effort,
    worker_label,
    worker_recovery_hint,
)
from audioanalysis.core.models import LlmModelConfig
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.infrastructure.http import OpenAIRestError, create_chat_completion


def ensure_worker_ready(
    model: LlmModelConfig | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> None:
    """Fail fast with a clear error when chat completions are not responsive."""
    if model is not None:
        base_url = model.base_url.rstrip("/")
        resolved_model = model.model
        api_key = model.api_key
        probe_timeout = local_worker_probe_timeout(settings=settings)
        configured_reasoning = model.reasoning_effort
    else:
        base_url = settings.get("LOCAL_MODEL_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/")
        resolved_model = local_model_name(settings=settings)
        api_key = settings.get("LOCAL_MODEL_API_KEY", "")
        probe_timeout = local_worker_probe_timeout(settings=settings)
        configured_reasoning = None
    model_name = resolved_model
    messages = [
        {"role": "system", "content": "Antworte nur mit ok."},
        {"role": "user", "content": "ok"},
    ]
    completion_kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "api_key": api_key,
        "max_tokens": 256,
        "base_url": base_url,
        "timeout": probe_timeout,
    }
    api_reasoning_effort = resolve_api_reasoning_effort(
        configured_reasoning,
        model_name=model_name,
        settings=settings,
        provider=model.provider if model is not None else None,
    )
    if api_reasoning_effort is not None:
        completion_kwargs["reasoning_effort"] = api_reasoning_effort
    temperature = local_model_temperature(settings=settings)
    if temperature is not None:
        completion_kwargs["temperature"] = temperature
    extra_body = local_model_extra_body(settings=settings)
    if extra_body is not None:
        completion_kwargs["extra_body"] = extra_body

    try:
        # Hold the shared slot semaphore for the network request, not just model lookup.
        with model.request_lock if model and model.request_lock else nullcontext():
            response = create_chat_completion(**completion_kwargs, settings=settings)
    except OpenAIRestError as exc:
        diagnostics = build_llm_diagnostics(
            messages[0]["content"],
            messages[1]["content"],
            operation="probe_local_worker",
            base_url=base_url,
            model_name=model_name,
            timeout_seconds=probe_timeout,
            max_tokens=256,
            reasoning_effort=None,
            settings=settings,
        )
        raise wrap_local_model_request_error(exc, diagnostics, settings=settings) from exc

    content = extract_assistant_content(response)
    if not content:
        diagnostics = build_llm_diagnostics(
            messages[0]["content"],
            messages[1]["content"],
            operation="probe_local_worker",
            base_url=base_url,
            model_name=model_name,
            timeout_seconds=probe_timeout,
            max_tokens=256,
            reasoning_effort=None,
            settings=settings,
        )
        raise LocalModelError(
            "\n".join(
                [
                    f"{worker_label(settings=settings)} antwortete auf die "
                    "Verfügbarkeitsprüfung "
                    "ohne verwertbaren Inhalt.",
                    diagnostics.format_error(
                        RuntimeError(
                            f"Local model {model_name} at "
                            f"{diagnostic_url(base_url)} returned no content."
                        )
                    ),
                    worker_recovery_hint(),
                ]
            )
        )


def ensure_local_worker_ready(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> None:
    ensure_worker_ready(None, settings=settings)

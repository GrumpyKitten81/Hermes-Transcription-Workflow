"""
Chat completion helper for a local OpenAI-compatible server (LM Studio).
"""

from __future__ import annotations

import time
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

from audioanalysis.core.chunking import local_model_max_tokens
from audioanalysis.core.diagnostics import diagnostic_url
from audioanalysis.core.llm import (
    LlmRequestDiagnostics,
    LocalModelError,
)
from audioanalysis.core.llm_options import (
    local_model_extra_body,
    local_model_name,
    local_model_temperature,
    local_model_timeout,
    local_reasoning_effort,
    resolve_api_reasoning_effort,
    worker_label,
    worker_recovery_hint,
)
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.core.telemetry import DiagnosticSink
from audioanalysis.infrastructure.http import OpenAIRestError, create_chat_completion

if TYPE_CHECKING:
    from audioanalysis.core.models import LlmModelConfig

_UNSET: object = object()


def classify_rest_failure(exc: OpenAIRestError) -> str:
    message = str(exc).lower()
    if "timed out" in message:
        return "timeout"
    if (
        "connection lost" in message
        or "remote end closed" in message
        or "connection reset" in message
        or "broken pipe" in message
    ):
        return "connection_lost"
    if "unreachable" in message or "connection refused" in message:
        return "unreachable"
    return "request_failed"


def describe_rest_failure(kind: str, *, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str:
    worker = worker_label(settings=settings)
    if kind == "timeout":
        return (
            f"{worker} hat nicht rechtzeitig geantwortet "
            "(überlastet, hängend oder noch am Laden)."
        )
    if kind == "connection_lost":
        return (
            f"Die Verbindung zu {worker} wurde unerwartet getrennt "
            "(Prozess abgestürzt, neu gestartet oder Verbindung zurückgesetzt)."
        )
    if kind == "unreachable":
        return f"{worker} ist nicht erreichbar."
    return f"Die Anfrage an {worker} ist fehlgeschlagen."


def wrap_local_model_request_error(
    exc: OpenAIRestError,
    diagnostics: LlmRequestDiagnostics,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> LocalModelError:
    kind = classify_rest_failure(exc)
    lines = [
        describe_rest_failure(kind, settings=settings),
        diagnostics.format_error(exc),
        worker_recovery_hint(),
    ]
    return LocalModelError("\n".join(lines))


def extract_finish_reason(response: dict[str, Any]) -> str:
    choices = response.get("choices", [])
    if not choices:
        return ""
    reason = choices[0].get("finish_reason", "")
    return reason if isinstance(reason, str) else ""


def extract_assistant_content(response: dict[str, Any]) -> str:
    choices = response.get("choices", [])
    if not choices:
        return ""

    message = choices[0].get("message", {})
    if not isinstance(message, dict):
        return ""

    content = message.get("content", "")
    reasoning = message.get("reasoning_content", "")
    if isinstance(reasoning, str) and reasoning.strip():
        if isinstance(content, str) and content.strip():
            return content.strip()
        return reasoning.strip()

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text", "")
                if isinstance(text, str) and text.strip():
                    text_parts.append(text.strip())
        return "\n".join(text_parts).strip()

    return ""


def build_llm_diagnostics(
    system_prompt: str,
    user_prompt: str,
    *,
    operation: str,
    base_url: str,
    model_name: str,
    timeout_seconds: float,
    extra: dict[str, str | int | float] | None = None,
    reasoning_effort: str | None | object = _UNSET,
    max_tokens: int | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> LlmRequestDiagnostics:
    resolved_reasoning = (
        local_reasoning_effort(settings=settings)
        if reasoning_effort is _UNSET
        else reasoning_effort
    )
    return LlmRequestDiagnostics(
        operation=operation,
        model=model_name,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        max_tokens=max_tokens or local_model_max_tokens(settings=settings),
        reasoning_effort=resolved_reasoning,
        system_chars=len(system_prompt),
        user_chars=len(user_prompt),
        extra=extra or {},
    )


def _resolve_request_config(
    model: LlmModelConfig | None,
    *,
    reasoning_effort: str | None | object,
    max_tokens: int | None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> tuple[str, str, str, float, str | None | object, int]:
    if model is not None:
        base_url = model.base_url.rstrip("/")
        model_name = model.model
        api_key = model.api_key
        timeout_seconds = model.timeout_seconds
        if reasoning_effort is _UNSET:
            # A profile's disabled reasoning is explicit, not an invitation to inherit
            # the legacy environment's default. LM Studio needs the explicit API value.
            resolved_reasoning: str | None | object = model.reasoning_effort or "none"
        else:
            resolved_reasoning = "none" if reasoning_effort is None else reasoning_effort
        resolved_max_tokens = max_tokens if max_tokens is not None else model.resolved_max_tokens
        return (
            base_url,
            model_name,
            api_key,
            timeout_seconds,
            resolved_reasoning,
            resolved_max_tokens,
        )

    base_url = settings.get("LOCAL_MODEL_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/")
    model_name = local_model_name(settings=settings)
    api_key = settings.get("LOCAL_MODEL_API_KEY", "")
    timeout_seconds = local_model_timeout(settings=settings)
    resolved_reasoning = reasoning_effort
    resolved_max_tokens = max_tokens or local_model_max_tokens(settings=settings)
    return base_url, model_name, api_key, timeout_seconds, resolved_reasoning, resolved_max_tokens


def complete_text(
    system_prompt: str,
    user_prompt: str,
    *,
    model: LlmModelConfig | None = None,
    operation: str = "local_llm",
    extra: dict[str, str | int | float] | None = None,
    reasoning_effort: str | None | object = _UNSET,
    max_tokens: int | None = None,
    fail_on_length_truncation: bool = True,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    diagnostics: DiagnosticSink | None = None,
) -> str:
    collector = diagnostics
    base_url, model_name, api_key, timeout_seconds, resolved_reasoning, resolved_max_tokens = (
        _resolve_request_config(
            model, reasoning_effort=reasoning_effort, max_tokens=max_tokens, settings=settings
        )
    )
    request_diagnostics = build_llm_diagnostics(
        system_prompt,
        user_prompt,
        operation=operation,
        base_url=base_url,
        model_name=model_name,
        timeout_seconds=timeout_seconds,
        extra=extra,
        reasoning_effort=resolved_reasoning,
        max_tokens=resolved_max_tokens,
        settings=settings,
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    completion_kwargs: dict[str, Any] = {
        "model": request_diagnostics.model,
        "messages": messages,
        "api_key": api_key,
        "max_tokens": request_diagnostics.max_tokens,
        "base_url": base_url,
        "timeout": request_diagnostics.timeout_seconds,
    }
    temperature = local_model_temperature(settings=settings)
    if temperature is not None:
        completion_kwargs["temperature"] = temperature
    extra_body = local_model_extra_body(settings=settings)
    if extra_body is not None:
        completion_kwargs["extra_body"] = extra_body
    api_reasoning_effort = resolve_api_reasoning_effort(
        request_diagnostics.reasoning_effort
        if isinstance(request_diagnostics.reasoning_effort, (str, type(None)))
        else None,
        model_name=request_diagnostics.model,
        settings=settings,
        provider=model.provider if model is not None else None,
    )
    if api_reasoning_effort is not None:
        completion_kwargs["reasoning_effort"] = api_reasoning_effort

    request_started = time.perf_counter()
    try:
        with model.request_lock if model and model.request_lock else nullcontext():
            response = create_chat_completion(**completion_kwargs, settings=settings)
    except OpenAIRestError as exc:
        error = wrap_local_model_request_error(exc, request_diagnostics, settings=settings)
        if api_key:
            error = LocalModelError(str(error).replace(api_key, "[redacted]"))
        raise error from None
    request_duration_s = time.perf_counter() - request_started

    content = extract_assistant_content(response)
    if not content:
        raise LocalModelError(
            request_diagnostics.format_error(
                RuntimeError(
                    f"Local model {request_diagnostics.model} at "
                    f"{diagnostic_url(base_url)} returned no content."
                )
            )
        )
    finish_reason = extract_finish_reason(response)
    if collector is not None:
        usage = response.get("usage")
        collector.record_llm_call(
            operation=operation,
            model=request_diagnostics.model,
            duration_s=request_duration_s,
            prompt_chars=request_diagnostics.total_chars,
            max_tokens=request_diagnostics.max_tokens,
            reasoning_effort=(
                request_diagnostics.reasoning_effort
                if isinstance(request_diagnostics.reasoning_effort, (str, type(None)))
                else None
            ),
            slot_id=model.slot_id if model is not None else None,
            finish_reason=finish_reason or None,
            usage=usage if isinstance(usage, dict) else None,
        )
    if finish_reason == "length" and fail_on_length_truncation:
        raise LocalModelError(
            request_diagnostics.format_error(
                RuntimeError(
                    "Local model response was truncated (finish_reason=length). "
                    "Reduce the input chunk size for this operation or raise its "
                    "operation-specific max-token limit / LOCAL_MODEL_MAX_TOKENS."
                )
            )
        )
    return content


def complete_json(
    system_prompt: str,
    user_prompt: str,
    *,
    model: LlmModelConfig | None = None,
    operation: str = "local_llm_json",
    extra: dict[str, str | int | float] | None = None,
    max_tokens: int | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    diagnostics: DiagnosticSink | None = None,
) -> str:
    """Like complete_text, but disables thinking/reasoning for strict JSON output."""
    return complete_text(
        system_prompt,
        user_prompt,
        model=model,
        operation=operation,
        extra=extra,
        reasoning_effort=None,
        max_tokens=max_tokens,
        settings=settings,
        diagnostics=diagnostics,
    )

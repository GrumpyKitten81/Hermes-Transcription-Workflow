"""Context."""

from __future__ import annotations

from typing import Any

from audioanalysis.core.diagnostics import diagnostic_url
from audioanalysis.core.llm import (
    LocalModelError,
)
from audioanalysis.core.llm_options import (
    lm_studio_server_root,
    local_model_min_context_length,
    local_model_name,
    local_model_timeout,
    model_identifiers_match,
    should_skip_context_length_check,
    validate_context_length,
)
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.infrastructure.http import OpenAIRestError, get_json


def _model_name_candidates(model_entry: dict[str, Any]) -> list[str]:
    candidates = [
        str(model_entry.get("key", "")),
        str(model_entry.get("display_name", "")),
        str(model_entry.get("id", "")),
    ]
    for instance in model_entry.get("loaded_instances", []):
        if isinstance(instance, dict):
            candidates.append(str(instance.get("id", "")))
    return [candidate for candidate in candidates if candidate.strip()]


def _context_length_from_loaded_instances(model_entry: dict[str, Any]) -> int | None:
    instances = model_entry.get("loaded_instances", [])
    if not isinstance(instances, list) or not instances:
        return None

    for instance in instances:
        if not isinstance(instance, dict):
            continue
        config = instance.get("config", {})
        if not isinstance(config, dict):
            continue
        context_length = config.get("context_length")
        if isinstance(context_length, int) and context_length > 0:
            return context_length
    return None


def extract_loaded_context_length(
    payload: dict[str, Any],
    model_name: str,
) -> tuple[int | None, int | None]:
    models = payload.get("models")
    if not isinstance(models, list):
        models = payload.get("data")
    if not isinstance(models, list):
        return None, None

    matched_max_context: int | None = None
    for model_entry in models:
        if not isinstance(model_entry, dict):
            continue
        model_type = str(model_entry.get("type", "llm")).lower()
        if model_type in {"embedding", "embeddings"}:
            continue

        candidates = _model_name_candidates(model_entry)
        if not any(model_identifiers_match(model_name, candidate) for candidate in candidates):
            continue

        max_context = model_entry.get("max_context_length")
        if isinstance(max_context, int) and max_context > 0:
            matched_max_context = max_context

        context_length = _context_length_from_loaded_instances(model_entry)
        if context_length is not None:
            return context_length, matched_max_context

    return None, matched_max_context


def fetch_lm_studio_context_length(
    *,
    model_name: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> int:
    resolved_model = model_name or local_model_name(settings=settings)
    server_root = lm_studio_server_root(base_url, settings=settings)
    resolved_api_key = api_key if api_key is not None else settings.get("LOCAL_MODEL_API_KEY", "")
    resolved_timeout = (
        timeout if timeout is not None else min(local_model_timeout(settings=settings), 30.0)
    )

    last_error: Exception | None = None
    for path in ("/api/v1/models", "/api/v0/models"):
        try:
            payload = get_json(
                path,
                api_key=resolved_api_key,
                timeout=resolved_timeout,
                base_url=server_root,
                settings=settings,
            )
        except OpenAIRestError as exc:
            last_error = exc
            continue

        context_length, _ = extract_loaded_context_length(payload, resolved_model)
        if context_length is not None:
            return context_length

    if last_error is not None:
        raise LocalModelError(
            "LM Studio Kontextprüfung fehlgeschlagen: Server nicht erreichbar oder "
            f"Modell-API nicht verfügbar ({diagnostic_url(server_root)}). Ursache: {last_error}"
        )

    raise LocalModelError(
        f"LM Studio: Kein geladenes Modell für '{resolved_model}' gefunden. "
        "Lade das konfigurierte Modell in LM Studio und starte den lokalen Server."
    )


def verify_lm_studio_context_length(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    if should_skip_context_length_check(settings=settings):
        return local_model_min_context_length(settings=settings)

    required = local_model_min_context_length(settings=settings)
    actual = fetch_lm_studio_context_length(settings=settings)
    if actual < required:
        raise LocalModelError(
            "LM Studio: Die Kontextlänge (KV-Cache) des geladenen Modells ist zu klein.\n"
            f"  Modell: {local_model_name(settings=settings)}\n"
            f"  Aktuell: {actual} Tokens\n"
            f"  Erforderlich: mindestens {required} Tokens\n"
            "Erhöhe in LM Studio die Context Length für das geladene Modell "
            f"(z. B. auf {required} oder mehr) und starte den Server neu."
        )
    return validate_context_length(actual)

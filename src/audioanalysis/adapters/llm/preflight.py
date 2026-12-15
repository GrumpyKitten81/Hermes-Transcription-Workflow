"""
LM Studio preflight: load the configured model and verify context length.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

from audioanalysis.adapters.llm.context import (
    _context_length_from_loaded_instances,
    _model_name_candidates,
    extract_loaded_context_length,
    fetch_lm_studio_context_length,
    verify_lm_studio_context_length,
)
from audioanalysis.adapters.llm.readiness import ensure_local_worker_ready, ensure_worker_ready
from audioanalysis.core.diagnostics import diagnostic_url
from audioanalysis.core.llm import LocalModelError
from audioanalysis.core.llm_options import (
    lm_studio_server_root,
    local_model_min_context_length,
    local_model_name,
    model_identifiers_match,
    should_skip_context_length_check,
)
from audioanalysis.core.models import LlmModelConfig
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.infrastructure.http import OpenAIRestError, get_json, post_json

DEFAULT_LM_STUDIO_LOAD_TIMEOUT_SECONDS = 600.0


@dataclass(frozen=True)
class LmStudioLinkStatus:
    local_device: str
    local_status: str
    remote_devices: tuple[tuple[str, str, tuple[str, ...]], ...]


def lm_studio_auto_load_enabled(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> bool:
    configured = settings.get("LM_STUDIO_AUTO_LOAD", "1").strip().lower()
    return configured not in {"0", "false", "no"}


def should_run_worker_probe(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> bool:
    """Chat probe can fail while the server is busy with a long completion (e.g. correction)."""
    configured = settings.get("LOCAL_MODEL_SKIP_WORKER_PROBE", "").strip().lower()
    if configured in {"1", "true", "yes"}:
        return False
    return lm_studio_auto_load_enabled(settings=settings)


def lm_studio_load_timeout(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float:
    configured = settings.get("LM_STUDIO_LOAD_TIMEOUT", "").strip()
    if configured:
        return float(configured)
    return DEFAULT_LM_STUDIO_LOAD_TIMEOUT_SECONDS


def _models_from_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    models = payload.get("models")
    if not isinstance(models, list):
        models = payload.get("data")
    if not isinstance(models, list):
        return []
    return [entry for entry in models if isinstance(entry, dict)]


def fetch_lm_studio_models(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> list[dict[str, Any]]:
    server_root = lm_studio_server_root(base_url, settings=settings)
    resolved_api_key = api_key if api_key is not None else settings.get("LOCAL_MODEL_API_KEY", "")
    resolved_timeout = (
        timeout if timeout is not None else min(lm_studio_load_timeout(settings=settings), 30.0)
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
        models = _models_from_payload(payload)
        if models:
            return models

    if last_error is not None:
        raise LocalModelError(
            "LM Studio Modellliste nicht erreichbar: "
            f"{diagnostic_url(server_root)} ({last_error})"
        )
    raise LocalModelError("LM Studio Modellliste lieferte keine Einträge.")


def iter_matching_model_entries(
    configured_name: str,
    models: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    for model_entry in models:
        model_type = str(model_entry.get("type", "llm")).lower()
        if model_type in {"embedding", "embeddings"}:
            continue
        candidates = _model_name_candidates(model_entry)
        if any(model_identifiers_match(configured_name, candidate) for candidate in candidates):
            matches.append(model_entry)
    return matches


def _model_entry_sort_key(model_entry: dict[str, Any]) -> tuple[int, int]:
    loaded = _context_length_from_loaded_instances(model_entry)
    loaded_rank = 1 if loaded is not None else 0
    max_context = model_entry.get("max_context_length")
    max_rank = max_context if isinstance(max_context, int) else 0
    return loaded_rank, max_rank


def resolve_model_key(
    configured_name: str,
    models: list[dict[str, Any]],
) -> str | None:
    matches = iter_matching_model_entries(configured_name, models)
    if not matches:
        return None

    preferred = sorted(matches, key=_model_entry_sort_key, reverse=True)[0]
    key = str(preferred.get("key", "")).strip()
    if key:
        return key

    for candidate in _model_name_candidates(preferred):
        if candidate.strip():
            return candidate.strip()
    return None


def resolve_target_context_length(
    configured_name: str,
    models: list[dict[str, Any]],
    required_context: int,
) -> int:
    target = required_context
    for model_entry in iter_matching_model_entries(configured_name, models):
        loaded = _context_length_from_loaded_instances(model_entry)
        if loaded is not None:
            return loaded
        max_context = model_entry.get("max_context_length")
        if isinstance(max_context, int) and max_context > target:
            target = max_context
    return target


def is_model_loaded_with_context(
    models: list[dict[str, Any]],
    configured_name: str,
    required_context: int,
) -> bool:
    payload = {"models": models}
    context_length, _ = extract_loaded_context_length(payload, configured_name)
    return context_length is not None and context_length >= required_context


def load_lm_studio_model(
    model_key: str,
    context_length: int,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> dict[str, Any]:
    server_root = lm_studio_server_root(base_url, settings=settings)
    resolved_api_key = api_key if api_key is not None else settings.get("LOCAL_MODEL_API_KEY", "")
    resolved_timeout = timeout if timeout is not None else lm_studio_load_timeout(settings=settings)
    payload = {
        "model": model_key,
        "context_length": context_length,
        "echo_load_config": True,
    }
    try:
        return post_json(
            "/api/v1/models/load",
            payload,
            api_key=resolved_api_key,
            timeout=resolved_timeout,
            base_url=server_root,
            settings=settings,
        )
    except OpenAIRestError as exc:
        raise LocalModelError(
            f"LM Studio konnte Modell '{model_key}' nicht laden "
            f"(context_length={context_length}): {exc}"
        ) from exc


def fetch_lm_studio_link_status() -> LmStudioLinkStatus | None:
    lms_path = shutil.which("lms")
    if not lms_path:
        return None

    try:
        result = subprocess.run(
            [lms_path, "link", "status"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if result.returncode != 0:
        return None
    output = result.stdout.strip() or result.stderr.strip()
    if not output:
        return None
    return parse_lm_studio_link_status(output)


def parse_lm_studio_link_status(output: str) -> LmStudioLinkStatus | None:
    local_device = ""
    local_status = ""
    remote_devices: list[tuple[str, str, tuple[str, ...]]] = []

    current_name = ""
    current_status = ""
    current_models: list[str] = []
    in_loaded_models = False

    for raw_line in output.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            continue

        local_match = re.match(r"This device:\s*(.+)$", stripped, flags=re.IGNORECASE)
        if local_match:
            local_device = local_match.group(1).strip()
            continue

        status_match = re.match(r"Status:\s*(.+)$", stripped, flags=re.IGNORECASE)
        if status_match and not current_name:
            local_status = status_match.group(1).strip()
            continue

        device_match = re.match(r"-\s+(.+)$", stripped)
        if device_match and not in_loaded_models and not stripped.lower().startswith("- loaded"):
            if current_name:
                remote_devices.append((current_name, current_status, tuple(current_models)))
            current_name = device_match.group(1).strip()
            current_status = ""
            current_models = []
            in_loaded_models = False
            continue

        if current_name:
            remote_status_match = re.match(r"Status:\s*(.+)$", stripped, flags=re.IGNORECASE)
            if remote_status_match:
                current_status = remote_status_match.group(1).strip()
                continue
            if stripped.lower().startswith("loaded models instances:"):
                in_loaded_models = True
                continue
            if in_loaded_models:
                model_match = re.match(r"-\s+(.+)$", stripped)
                if model_match:
                    current_models.append(model_match.group(1).strip())
                    continue

    if current_name:
        remote_devices.append((current_name, current_status, tuple(current_models)))

    if not local_device and not remote_devices:
        return None
    return LmStudioLinkStatus(
        local_device=local_device,
        local_status=local_status,
        remote_devices=tuple(remote_devices),
    )


def describe_model_runtime(
    configured_name: str,
    link_status: LmStudioLinkStatus | None,
) -> str | None:
    if link_status is None:
        return None

    for device_name, device_status, loaded_models in link_status.remote_devices:
        if device_status.lower() != "connected":
            continue
        if any(model_identifiers_match(configured_name, loaded) for loaded in loaded_models):
            return f"via LM Link auf {device_name}"

    for device_name, device_status, loaded_models in link_status.remote_devices:
        if device_status.lower() != "connected":
            continue
        if loaded_models:
            continue
        return f"LM Link aktiv ({device_name} verbunden)"

    if link_status.remote_devices:
        return "via LM Link (Remote-Geraet)"
    return None


def verify_lm_studio_context_for_config(
    config: LlmModelConfig, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> int:
    if settings.get("LOCAL_MODEL_SKIP_CONTEXT_CHECK", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        return config.min_context_length
    actual = fetch_lm_studio_context_length(
        model_name=config.model,
        base_url=config.base_url,
        api_key=config.api_key or None,
        settings=settings,
    )
    if actual < config.min_context_length:
        raise LocalModelError(
            "LM Studio: Die Kontextlänge (KV-Cache) des geladenen Modells ist zu klein.\n"
            f"  Slot: {config.slot_id}\n"
            f"  Modell: {config.model}\n"
            f"  Aktuell: {actual} Tokens\n"
            f"  Erforderlich: mindestens {config.min_context_length} Tokens\n"
            "Erhöhe in LM Studio die Context Length für das geladene Modell "
            f"(z. B. auf {config.min_context_length} oder mehr) und starte den Server neu."
        )
    return actual


def fetch_openai_compatible_models(
    *,
    base_url: str,
    api_key: str | None = None,
    timeout: float | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> list[dict[str, Any]]:
    resolved_api_key = api_key if api_key is not None else settings.get("LOCAL_MODEL_API_KEY", "")
    resolved_timeout = timeout if timeout is not None else 30.0
    endpoint = base_url.rstrip("/")
    try:
        payload = get_json(
            "/models",
            api_key=resolved_api_key,
            timeout=resolved_timeout,
            base_url=endpoint,
            settings=settings,
        )
    except OpenAIRestError as exc:
        raise LocalModelError(
            "OpenAI-kompatibler Server: Modellliste nicht erreichbar " f"({endpoint}/models): {exc}"
        ) from exc
    models = _models_from_payload(payload)
    if not models:
        raise LocalModelError(
            f"OpenAI-kompatibler Server lieferte keine Modelle: {endpoint}/models"
        )
    return models


def ensure_openai_compatible_ready_for_config(
    config: LlmModelConfig, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> int:
    configured_name = config.model
    models = fetch_openai_compatible_models(
        base_url=config.base_url, api_key=config.api_key or None, settings=settings
    )
    if not iter_matching_model_entries(configured_name, models):
        raise LocalModelError(
            f"OpenAI-kompatibler Server: Modell '{configured_name}' "
            f"(Slot '{config.slot_id}') nicht in /models. "
            "Starte Strata und lade das konfigurierte Modell."
        )

    if should_skip_context_length_check(settings=settings):
        context_length = config.min_context_length
    elif config.effective_context_length is not None:
        context_length = max(config.effective_context_length, config.min_context_length)
    else:
        context_length = config.min_context_length

    print(
        f"OpenAI-kompatibel: Slot '{config.slot_id}' ({configured_name}) "
        f"bereit (Kontext {context_length}).",
        flush=True,
    )
    if should_run_worker_probe(settings=settings):
        ensure_worker_ready(config, settings=settings)
    return context_length


def ensure_lm_studio_ready_for_config(
    config: LlmModelConfig, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> int:
    configured_name = config.model
    required_context = config.min_context_length
    models = fetch_lm_studio_models(
        base_url=config.base_url, api_key=config.api_key or None, settings=settings
    )
    link_status = fetch_lm_studio_link_status()
    runtime = describe_model_runtime(configured_name, link_status)

    if is_model_loaded_with_context(models, configured_name, required_context):
        actual = fetch_lm_studio_context_length(
            model_name=configured_name,
            base_url=config.base_url,
            api_key=config.api_key or None,
            settings=settings,
        )
        if runtime:
            print(
                f"LM Studio Modell '{config.slot_id}' aktiv {runtime}.",
                flush=True,
            )
        return verify_lm_studio_context_for_config(
            config.with_effective_context(actual), settings=settings
        )

    if not lm_studio_auto_load_enabled(settings=settings):
        hint = (
            f"LM Studio: Modell '{configured_name}' (Slot '{config.slot_id}') ist nicht mit "
            f"mindestens {required_context} Kontext geladen. "
            "Lade das Modell in LM Studio/LM Link oder setze LM_STUDIO_AUTO_LOAD=1."
        )
        if runtime:
            hint += f" ({runtime})"
        raise LocalModelError(hint)

    model_key = resolve_model_key(configured_name, models)
    if not model_key:
        raise LocalModelError(
            f"LM Studio: Modell '{configured_name}' (Slot '{config.slot_id}') wurde weder lokal "
            "noch in LM Link gefunden. Installiere das Modell oder verbinde das Remote-Geraet."
        )

    target_context = resolve_target_context_length(configured_name, models, required_context)
    load_hint = f" ({runtime})" if runtime else ""
    print(
        f"Lade LM-Studio-Modell '{model_key}' (Slot '{config.slot_id}') "
        f"mit Kontext {target_context}{load_hint}...",
        flush=True,
    )
    load_lm_studio_model(
        model_key,
        target_context,
        base_url=config.base_url,
        api_key=config.api_key or None,
        settings=settings,
    )
    return verify_lm_studio_context_for_config(config, settings=settings)


def ensure_lm_studio_ready(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    configured_name = local_model_name(settings=settings)
    required_context = local_model_min_context_length(settings=settings)
    models = fetch_lm_studio_models(settings=settings)
    link_status = fetch_lm_studio_link_status()
    runtime = describe_model_runtime(configured_name, link_status)

    if is_model_loaded_with_context(models, configured_name, required_context):
        actual = fetch_lm_studio_context_length(model_name=configured_name, settings=settings)
        if should_run_worker_probe(settings=settings):
            ensure_local_worker_ready(settings=settings)
        if runtime:
            print(f"LM Studio Modell aktiv {runtime}.", flush=True)
        return actual

    if not lm_studio_auto_load_enabled(settings=settings):
        hint = (
            f"LM Studio: Modell '{configured_name}' ist nicht mit mindestens "
            f"{required_context} Kontext geladen. "
            "Lade das Modell in LM Studio/LM Link oder setze LM_STUDIO_AUTO_LOAD=1."
        )
        if runtime:
            hint += f" ({runtime})"
        raise LocalModelError(hint)

    model_key = resolve_model_key(configured_name, models)
    if not model_key:
        raise LocalModelError(
            f"LM Studio: Modell '{configured_name}' wurde weder lokal noch in LM Link gefunden. "
            "Installiere das Modell oder verbinde das Remote-Geraet."
        )

    target_context = resolve_target_context_length(configured_name, models, required_context)
    load_hint = f" ({runtime})" if runtime else ""
    print(
        f"Lade LM-Studio-Modell '{model_key}' mit Kontext {target_context}{load_hint}...",
        flush=True,
    )
    load_lm_studio_model(model_key, target_context, settings=settings)
    actual = verify_lm_studio_context_length(settings=settings)
    if should_run_worker_probe(settings=settings):
        ensure_local_worker_ready(settings=settings)
    return actual

"""
Run profiles: named model slots and per-step routing.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from audioanalysis.config.environment import secret_value
from audioanalysis.config.resources import resource_root
from audioanalysis.core.chunking import (
    DEFAULT_LOCAL_MODEL_MAX_TOKENS,
)
from audioanalysis.core.llm import (
    DEFAULT_LOCAL_MODEL_MIN_CONTEXT_LENGTH,
    DEFAULT_LOCAL_MODEL_TIMEOUT_SECONDS,
)
from audioanalysis.core.models import (
    DEFAULT_STEP_SLOT,
    PIPELINE_STEP_NAMES,
    AsrConfig,
    ChunkOverrides,
    LlmModelConfig,
    RunProfile,
)
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

DEFAULT_RUN_PROFILE_PATH = resource_root() / "run_profile.json"


def _parse_max_tokens(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        stripped = raw.strip().lower()
        if stripped in {"", "auto"}:
            return None
        return max(512, int(stripped))
    return max(512, int(raw))


def _parse_model_config(
    slot_id: str,
    data: Mapping[str, Any],
    *,
    provider: str,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> LlmModelConfig:
    if "api_key" in data:
        raise ValueError(
            f"Model slot {slot_id!r}: use LOCAL_MODEL_API_KEY instead of api_key in the profile."
        )
    model = str(data.get("model", "")).strip()
    if not model:
        raise ValueError(f"Model slot '{slot_id}' must define 'model'.")
    base_url = str(data.get("base_url", "http://127.0.0.1:1234/v1")).strip().rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1" if "/v1" not in base_url else base_url
    min_context = int(data.get("min_context_length", DEFAULT_LOCAL_MODEL_MIN_CONTEXT_LENGTH))
    if "max_tokens" in data:
        max_tokens = _parse_max_tokens(data.get("max_tokens"))
    else:
        max_tokens = DEFAULT_LOCAL_MODEL_MAX_TOKENS
    reasoning = str(data.get("reasoning_effort", "none")).strip().lower()
    reasoning_effort = None if reasoning in {"", "none", "off"} else reasoning
    timeout_seconds = float(data.get("timeout_seconds", DEFAULT_LOCAL_MODEL_TIMEOUT_SECONDS))
    key_env = data.get("api_key_env", "LOCAL_MODEL_API_KEY")
    if not isinstance(key_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key_env):
        raise ValueError(f"Model slot {slot_id!r}: api_key_env must name an environment variable")
    api_key = secret_value(key_env, settings=settings)
    if "api_key_env" in data and not api_key:
        raise ValueError(f"Model slot {slot_id!r}: environment variable {key_env} is required")
    device = str(data.get("device", "local")).strip() or "local"
    chunk_overrides = ChunkOverrides.from_dict(data.get("chunk_overrides"))
    effective = data.get("effective_context_length")
    effective_context_length = int(effective) if effective not in (None, "") else None
    return LlmModelConfig(
        slot_id=slot_id,
        model=model,
        base_url=base_url,
        min_context_length=max(1024, min_context),
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        timeout_seconds=max(30.0, timeout_seconds),
        api_key=api_key,
        device=device,
        provider=provider,
        effective_context_length=effective_context_length,
        chunk_overrides=chunk_overrides,
        settings=settings,
    )


def parse_run_profile(
    data: Mapping[str, Any], *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> RunProfile:
    version = int(data.get("version", 1))
    provider = str(data.get("provider", "lm_studio")).strip() or "lm_studio"
    asr_block = data.get("asr")
    asr = AsrConfig.from_dict(asr_block if isinstance(asr_block, dict) else None)

    raw_models = data.get("models")
    if not isinstance(raw_models, dict) or not raw_models:
        raise ValueError("Run profile must define a non-empty 'models' object.")
    models = {
        str(slot_id): _parse_model_config(str(slot_id), entry, provider=provider, settings=settings)
        for slot_id, entry in raw_models.items()
        if isinstance(entry, dict)
    }
    if not models:
        raise ValueError("Run profile contains no valid model slots.")

    raw_steps = data.get("steps") or {}
    if not isinstance(raw_steps, dict):
        raise ValueError("Run profile 'steps' must be an object.")
    steps = {str(step): str(slot) for step, slot in raw_steps.items()}

    return RunProfile(
        version=version,
        provider=provider,
        models=models,
        steps=steps,
        asr=asr,
    )


def profile_from_settings(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> RunProfile:
    """Build a single-slot profile from legacy LOCAL_MODEL_* environment variables."""
    model = settings.get("LOCAL_MODEL_NAME", "google/gemma-4-26b-a4b-qat").strip()
    base_url = settings.get("LOCAL_MODEL_BASE_URL", "http://127.0.0.1:1234/v1").strip().rstrip("/")
    min_context = int(
        settings.get("LOCAL_MODEL_MIN_CONTEXT_LENGTH", str(DEFAULT_LOCAL_MODEL_MIN_CONTEXT_LENGTH))
    )
    effective_raw = settings.get("LOCAL_MODEL_EFFECTIVE_CONTEXT_LENGTH", "").strip()
    effective_context = int(effective_raw) if effective_raw else None
    max_tokens_raw = settings.get("LOCAL_MODEL_MAX_TOKENS", str(DEFAULT_LOCAL_MODEL_MAX_TOKENS))
    if max_tokens_raw.strip().lower() == "auto":
        max_tokens = None
    else:
        max_tokens = _parse_max_tokens(max_tokens_raw) or DEFAULT_LOCAL_MODEL_MAX_TOKENS
    reasoning_raw = settings.get("LOCAL_MODEL_REASONING_EFFORT", "none").strip().lower()
    reasoning_effort = None if reasoning_raw in {"", "none"} else reasoning_raw
    timeout_seconds = float(
        settings.get("LOCAL_MODEL_TIMEOUT", str(DEFAULT_LOCAL_MODEL_TIMEOUT_SECONDS))
    )
    api_key = settings.get("LOCAL_MODEL_API_KEY", "").strip()
    asr = AsrConfig.from_settings(settings)

    default_model = LlmModelConfig(
        slot_id=DEFAULT_STEP_SLOT,
        model=model,
        base_url=base_url if base_url.endswith("/v1") else f"{base_url}/v1",
        min_context_length=min_context,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        timeout_seconds=timeout_seconds,
        api_key=api_key,
        device="local",
        effective_context_length=effective_context,
        settings=settings,
    )
    steps = {step: DEFAULT_STEP_SLOT for step in PIPELINE_STEP_NAMES}
    return RunProfile(
        version=1,
        provider="lm_studio",
        models={DEFAULT_STEP_SLOT: default_model},
        steps=steps,
        asr=asr,
    )


def resolve_run_profile_path(
    path: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> Path | None:
    if path is not None:
        return path
    configured = settings.get("RUN_PROFILE_PATH", "").strip()
    if configured:
        return Path(configured)
    if DEFAULT_RUN_PROFILE_PATH.is_file():
        return DEFAULT_RUN_PROFILE_PATH
    return None


def load_run_profile(
    path: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> RunProfile:
    resolved = resolve_run_profile_path(path, settings=settings)
    if resolved is None:
        return profile_from_settings(settings=settings)
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Run profile must be a JSON object: {resolved}")
    return parse_run_profile(data, settings=settings)

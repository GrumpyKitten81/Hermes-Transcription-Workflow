"""Contexts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from audioanalysis.config.resources import resource_root
from audioanalysis.core.contexts import parse_transcript_context
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

DEFAULT_CONTEXT_CONFIG = resource_root() / "contexts.json"


def resolve_context_config_path(
    config_path: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> Path:
    if config_path is not None:
        return config_path
    env_path = settings.get("CONTEXT_CONFIG_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_CONTEXT_CONFIG


def load_context_config(
    config_path: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> dict[str, Any]:
    path = resolve_context_config_path(config_path, settings=settings)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Context config must be a JSON object.")

    raw_contexts = data.get("contexts")
    if not isinstance(raw_contexts, list) or not raw_contexts:
        raise ValueError("Context config must define a non-empty contexts array.")

    contexts = [parse_transcript_context(item) for item in raw_contexts if isinstance(item, dict)]
    if not contexts:
        raise ValueError("Context config must define at least one valid context.")

    classification_prompt = str(data.get("classification_prompt", "")).strip()
    correction_base_prompt = str(data.get("correction_base_prompt", "")).strip()
    if not classification_prompt or not correction_base_prompt:
        raise ValueError(
            "Context config must define classification_prompt and correction_base_prompt."
        )

    return {
        "contexts": contexts,
        "classification_prompt": classification_prompt,
        "correction_base_prompt": correction_base_prompt,
    }

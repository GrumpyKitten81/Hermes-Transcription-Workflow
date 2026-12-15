"""Tagging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from audioanalysis.config.resources import resource_root
from audioanalysis.core.errors import TaggingError
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

DEFAULT_TAGGING_CONFIG_PATH = resource_root() / "tagging.json"


def tagging_config_path(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> Path:
    configured = settings.get("TAGGING_CONFIG_PATH", "").strip()
    return Path(configured) if configured else DEFAULT_TAGGING_CONFIG_PATH


def load_tagging_config(
    path: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> dict[str, Any]:
    config_path = path or tagging_config_path(settings=settings)
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TaggingError(f"Tagging-Konfiguration nicht lesbar: {config_path}: {exc}") from exc
    for key in ("system_prompt", "user_prompt", "merge_prompt", "example_file"):
        if not str(config.get(key, "")).strip():
            raise TaggingError(f"Tagging-Konfiguration ohne '{key}': {config_path}")
    example_path = config_path.parent / str(config["example_file"])
    try:
        config["_example"] = example_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise TaggingError(f"Tagging-Beispiel nicht lesbar: {example_path}: {exc}") from exc
    return config

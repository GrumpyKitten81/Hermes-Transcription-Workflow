"""
Configuration and prompt assembly for local transcript analysis.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from audioanalysis.config.resources import resource_root
from audioanalysis.core.prompting import PromptTemplate
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

DEFAULT_ANALYSIS_CONFIG = resource_root() / "analysis.json"


def resolve_analysis_config_path(
    config_path: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> Path:
    if config_path is not None:
        return config_path
    env_path = settings.get("ANALYSIS_CONFIG_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_ANALYSIS_CONFIG


def load_analysis_config(
    config_path: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> dict[str, Any]:
    path = resolve_analysis_config_path(config_path, settings=settings)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Analysis config must be a JSON object.")

    system_prompt = str(data.get("system_prompt", "")).strip()
    example_file = str(data.get("example_file", "")).strip()
    user_prompt_template = str(data.get("user_prompt_template", "")).strip()
    if not system_prompt:
        raise ValueError("Analysis config must define system_prompt.")
    if not example_file:
        raise ValueError("Analysis config must define example_file.")
    if not user_prompt_template:
        raise ValueError("Analysis config must define user_prompt_template.")

    raw_context_prompts = data.get("context_prompts", {})
    context_prompts: dict[str, str] = {}
    if isinstance(raw_context_prompts, dict):
        for key, value in raw_context_prompts.items():
            prompt = str(value).strip()
            if prompt:
                context_prompts[str(key).strip()] = prompt

    return {
        "config_path": path,
        "system_prompt": system_prompt,
        "example_file": example_file,
        "user_prompt_template": user_prompt_template,
        "context_prompts": context_prompts,
    }


def load_example_template(config: dict[str, Any]) -> str:
    config_path: Path = config["config_path"]
    example_path = config_path.parent / config["example_file"]
    if not example_path.is_file():
        raise FileNotFoundError(f"Analysis example template not found: {example_path}")
    return example_path.read_text(encoding="utf-8").strip()


def load_analysis_template(
    config_path: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> PromptTemplate:
    config = load_analysis_config(config_path, settings=settings)
    return PromptTemplate(config, load_example_template(config))

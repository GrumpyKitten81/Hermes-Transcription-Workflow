"""
Configuration and prompt assembly for requirements extraction from transcripts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from audioanalysis.config.resources import resource_root
from audioanalysis.core.identifiers import safe_report_id
from audioanalysis.core.prompting import PromptTemplate
from audioanalysis.core.requirements import (
    RequirementsConfigError,
    parse_requirement_topic,
)
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

DEFAULT_REQUIREMENTS_CONFIG = resource_root() / "requirements.json"


def resolve_requirements_config_path(
    config_path: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> Path:
    if config_path is not None:
        return config_path
    env_path = settings.get("REQUIREMENTS_CONFIG_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_REQUIREMENTS_CONFIG


def load_requirements_config(
    config_path: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> dict[str, Any]:
    path = resolve_requirements_config_path(config_path, settings=settings)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RequirementsConfigError("Requirements config must be a JSON object.")

    raw_topics = data.get("topics")
    if not isinstance(raw_topics, list) or not raw_topics:
        raise RequirementsConfigError("Requirements config must define a non-empty topics array.")

    topics = [parse_requirement_topic(item) for item in raw_topics if isinstance(item, dict)]
    if not topics:
        raise RequirementsConfigError("Requirements config must define at least one valid topic.")

    trigger_context_id = safe_report_id(str(data.get("trigger_context_id", "")))
    classification_system_prompt = str(data.get("classification_system_prompt", "")).strip()
    classification_prompt = str(data.get("classification_prompt", "")).strip()
    extraction_system_prompt = str(data.get("extraction_system_prompt", "")).strip()
    extraction_prompt_template = str(data.get("extraction_prompt_template", "")).strip()
    example_file = str(data.get("example_file", "")).strip()

    required = {
        "trigger_context_id": trigger_context_id,
        "classification_system_prompt": classification_system_prompt,
        "classification_prompt": classification_prompt,
        "extraction_system_prompt": extraction_system_prompt,
        "extraction_prompt_template": extraction_prompt_template,
        "example_file": example_file,
    }
    missing = [key for key, value in required.items() if not value]
    if missing:
        raise RequirementsConfigError(
            f"Requirements config missing required fields: {', '.join(missing)}"
        )

    return {
        "config_path": path,
        "trigger_context_id": trigger_context_id,
        "classification_system_prompt": classification_system_prompt,
        "classification_prompt": classification_prompt,
        "extraction_system_prompt": extraction_system_prompt,
        "extraction_prompt_template": extraction_prompt_template,
        "example_file": example_file,
        "topics": topics,
    }


def load_requirements_example(config: dict[str, Any]) -> str:
    config_path: Path = config["config_path"]
    example_path = config_path.parent / config["example_file"]
    if not example_path.is_file():
        raise FileNotFoundError(f"Requirements example template not found: {example_path}")
    return example_path.read_text(encoding="utf-8").strip()


def load_requirements_template(
    config_path: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> PromptTemplate:
    config = load_requirements_config(config_path, settings=settings)
    return PromptTemplate(config, load_requirements_example(config))

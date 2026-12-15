"""
Configuration, prompts, validation, and merge for transcript folder classification.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from audioanalysis.config.resources import resource_root
from audioanalysis.core.identifiers import safe_report_id
from audioanalysis.core.prompting import PromptTemplate
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.core.taxonomy import (
    FolderLabel,
    FolderTaxonomyConfigError,
    _parse_confidence,
    parse_folder_category,
    parse_unknown_label,
)

DEFAULT_FOLDER_TAXONOMY_PATH = resource_root() / "folder_taxonomy.json"


def resolve_folder_taxonomy_path(
    config_path: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> Path:
    if config_path is not None:
        return config_path
    env_path = settings.get("FOLDER_TAXONOMY_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_FOLDER_TAXONOMY_PATH


def load_folder_taxonomy_config(
    config_path: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> dict[str, Any]:
    path = resolve_folder_taxonomy_path(config_path, settings=settings)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise FolderTaxonomyConfigError("Folder taxonomy config must be a JSON object.")

    raw_categories = data.get("categories")
    if not isinstance(raw_categories, list) or not raw_categories:
        raise FolderTaxonomyConfigError("Config must define a non-empty categories array.")

    categories = [parse_folder_category(item) for item in raw_categories if isinstance(item, dict)]
    if not categories:
        raise FolderTaxonomyConfigError("Config must define at least one valid category.")

    unknown = parse_unknown_label(data.get("unknown", {}))
    all_labels: list[FolderLabel] = []
    for category in categories:
        all_labels.extend(category.labels)
    if unknown.id in {label.id for label in all_labels}:
        raise FolderTaxonomyConfigError("unknown id must not duplicate a regular label id.")
    all_labels.append(unknown)

    classification_system_prompt = str(data.get("classification_system_prompt", "")).strip()
    classification_prompt = str(data.get("classification_prompt", "")).strip()
    example_file = str(data.get("example_file", "")).strip()
    if not classification_system_prompt or not classification_prompt or not example_file:
        raise FolderTaxonomyConfigError(
            "Config must define classification_system_prompt, classification_prompt, "
            "and example_file."
        )

    unknown_label_id = safe_report_id(str(data.get("unknown_label_id", unknown.id)))
    if unknown_label_id != unknown.id:
        raise FolderTaxonomyConfigError("unknown_label_id must match unknown.id.")

    return {
        "config_path": path,
        "schema_version": int(data.get("schema_version", 1)),
        "classification_system_prompt": classification_system_prompt,
        "classification_prompt": classification_prompt,
        "example_file": example_file,
        "min_primary_confidence": _parse_confidence(data.get("min_primary_confidence", 0.65)),
        "min_candidate_confidence": _parse_confidence(data.get("min_candidate_confidence", 0.35)),
        "unknown_label_id": unknown_label_id,
        "categories": categories,
        "unknown": unknown,
        "labels": tuple(all_labels),
    }


def load_classification_example(config: dict[str, Any]) -> str:
    config_path: Path = config["config_path"]
    example_path = config_path.parent / config["example_file"]
    if not example_path.is_file():
        raise FileNotFoundError(f"Folder classification example not found: {example_path}")
    return example_path.read_text(encoding="utf-8").strip()


def load_folder_template(
    config_path: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> PromptTemplate:
    config = load_folder_taxonomy_config(config_path, settings=settings)
    return PromptTemplate(config, load_classification_example(config))

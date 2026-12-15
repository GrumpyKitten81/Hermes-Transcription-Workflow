"""Resolve workflow settings separately from model-routing profiles."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from audioanalysis.config.resources import resource_root
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

FIELDS = {
    "output_dir": ("OUTPUT_DIR", "./output"),
    "temp_dir": ("AUDIOANALYSIS_TEMP_DIR", None),
    "archive_dir": ("AUDIOANALYSIS_ARCHIVE_DIR", None),
    "delivery_dir": ("AUDIOANALYSIS_ONEDRIVE_DELIVERY_DIR", None),
    "run_profile": ("RUN_PROFILE_PATH", None),
    "evaluations_config": ("AUDIOANALYSIS_EVALUATIONS_CONFIG", None),
    "parallel_jobs": ("AUDIOANALYSIS_PARALLEL_JOBS", 1),
    "language": ("AUDIOANALYSIS_LANGUAGE", "AUTO"),
    "context": ("AUDIOANALYSIS_CONTEXT", None),
    "analysis": ("PIPELINE_ANALYSIS_ENABLED", False),
    "requirements": ("PIPELINE_REQUIREMENTS_ENABLED", False),
    "topic_classification": ("PIPELINE_TOPIC_CLASSIFICATION_ENABLED", False),
    "tagging": ("PIPELINE_TAGGING_ENABLED", True),
}
PATH_FIELDS = {
    "output_dir",
    "temp_dir",
    "archive_dir",
    "delivery_dir",
    "run_profile",
    "context",
    "evaluations_config",
}


def read_config(path: str | Path | None) -> tuple[dict, Path]:
    if path is None:
        return {}, Path.cwd()
    path = Path(path).expanduser().resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Workflow config must be a JSON object")
    unknown = set(data) - set(FIELDS) - {"inbox", "schedule"}
    if unknown:
        raise ValueError(f"Unknown workflow settings: {', '.join(sorted(unknown))}")
    return data, path.parent


@dataclass(frozen=True)
class WorkflowConfig:
    output_dir: Path
    temp_dir: Path | None
    archive_dir: Path | None
    delivery_dir: Path | None
    run_profile: Path | None
    parallel_jobs: int
    language: str
    context: Path | None
    analysis: bool
    requirements: bool
    topic_classification: bool
    tagging: bool
    evaluations_config: Path | None = None


def resolve_config(args, *, settings: RuntimeSettings = DEFAULT_SETTINGS) -> WorkflowConfig:
    path = getattr(args, "config", None) or settings.get("AUDIOANALYSIS_CONFIG")
    data, base = read_config(path)
    resolved = {}
    for key, (env, default) in FIELDS.items():
        if key == "topic_classification" and sys.platform == "darwin":
            default = True
        value = getattr(args, key, None)
        origin = Path.cwd()
        if value is None:
            if env in settings:
                value = settings[env]
            elif key in data:
                value = data[key]
                origin = base
            else:
                value = default
                if key == "run_profile":
                    preset = (
                        "run_profile_strata.json"
                        if sys.platform == "darwin"
                        else "run_profile_lm_link_multi.json"
                        if sys.platform == "win32"
                        else "run_profile.json"
                    )
                    value = str(resource_root() / preset)
        if key in PATH_FIELDS:
            if value is not None and not isinstance(value, (str, Path)) and value is not False:
                raise ValueError(f"{key} must be a path string")
            if value is None or str(value).strip().lower() in {"", "false", "off", "0"}:
                value = None
            else:
                value = Path(value).expanduser()
                value = (origin / value).resolve() if not value.is_absolute() else value.resolve()
        if isinstance(default, bool):
            if isinstance(value, str):
                if value.lower() not in {"1", "0", "true", "false", "yes", "no", "on", "off"}:
                    raise ValueError(f"Invalid boolean for {key}")
                value = value.lower() in {"1", "true", "yes", "on"}
            elif not isinstance(value, bool):
                raise ValueError(f"Invalid boolean for {key}")
        resolved[key] = value
    if isinstance(resolved["parallel_jobs"], bool) or not isinstance(
        resolved["parallel_jobs"], (str, int)
    ):
        raise ValueError("parallel_jobs must be a positive integer")
    resolved["parallel_jobs"] = int(resolved["parallel_jobs"])
    if resolved["parallel_jobs"] < 1:
        raise ValueError("parallel_jobs must be positive")
    resolved["language"] = str(resolved["language"]).upper()
    if resolved["language"] not in {"AUTO", "DE", "EN", "ES"}:
        raise ValueError("language must be AUTO, DE, EN or ES")
    if resolved["output_dir"] is None:
        raise ValueError("output_dir cannot be disabled")
    return WorkflowConfig(**resolved)


def workflow_settings(config: WorkflowConfig, settings: RuntimeSettings):
    values = {
        "TRANSCRIPTION_BACKEND": "local",
        "PIPELINE_ANALYSIS_ENABLED": str(config.analysis).lower(),
        "PIPELINE_REQUIREMENTS_ENABLED": str(config.requirements).lower(),
        "PIPELINE_TOPIC_CLASSIFICATION_ENABLED": str(config.topic_classification).lower(),
        "PIPELINE_TAGGING_ENABLED": str(config.tagging).lower(),
        "LM_STUDIO_AUTO_LOAD": settings.get("LM_STUDIO_AUTO_LOAD", "0"),
    }
    if config.evaluations_config is not None:
        values["AUDIOANALYSIS_EVALUATIONS_CONFIG"] = str(config.evaluations_config)
    else:
        values["AUDIOANALYSIS_EVALUATIONS_CONFIG"] = ""
    if config.run_profile is not None:
        values["RUN_PROFILE_PATH"] = str(config.run_profile)
    return settings.with_values(values)

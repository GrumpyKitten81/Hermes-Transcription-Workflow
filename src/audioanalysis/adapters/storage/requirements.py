"""Requirements."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from audioanalysis.core.llm_options import local_model_name
from audioanalysis.core.ports import ArtifactLayout
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def save_topic_classification_report(
    topic_classification: dict[str, Any],
    *,
    layout: ArtifactLayout,
    transcript_context_id: str,
    source_file: str | None = None,
    model_name: str | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> Path:
    """Persist requirement-topic classification without full requirements extraction."""
    path = layout.topic_classification_path
    resolved_model = model_name or local_model_name(settings=settings)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": resolved_model,
        "transcript_context_id": transcript_context_id,
        "source_file": source_file,
        "topic_classification": topic_classification,
    }
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def requirements_output_path(cleaned_path: Path) -> Path:
    stem = cleaned_path.stem
    if stem.endswith("_transcript_bereinigt"):
        base = stem
    elif "_transcript_bereinigt" in stem:
        base = stem
    else:
        base = f"{stem}_requirements"
    return cleaned_path.with_name(f"{base}_requirements.json")


def save_requirements_report(
    data: dict[str, Any],
    output_dir: Path | None = None,
    base_name: str = "",
    *,
    layout: ArtifactLayout | None = None,
) -> Path:
    if layout is not None:
        path = layout.requirements_path
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        if output_dir is None:
            raise ValueError("output_dir is required when layout is not provided")
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{base_name}_requirements_{timestamp}.json"
        path = output_dir / filename
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path

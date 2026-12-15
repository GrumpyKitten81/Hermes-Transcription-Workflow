"""Preprocessing."""

from __future__ import annotations

import json
from pathlib import Path

from audioanalysis.adapters.storage.layout import cleaned_transcript_path_for
from audioanalysis.adapters.storage.review import write_correction_review
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.core.transcript import (
    ContextClassification,
)
from audioanalysis.processing.quality import apply_transcript_structure


def save_preprocessed_transcript(
    *,
    transcript_path: Path,
    json_path: Path,
    original_text: str,
    cleaned_text: str,
    classification: ContextClassification,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> Path:
    cleaned_path = cleaned_transcript_path_for(transcript_path)
    structured_cleaned = apply_transcript_structure(cleaned_text, settings=settings)
    cleaned_path.write_text(structured_cleaned + "\n", encoding="utf-8")

    if json_path.is_file():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data["original_text"] = original_text
            data["cleaned_text"] = structured_cleaned
            data["context_id"] = classification.context_id
            data["context_label"] = classification.label
            json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    warnings = write_correction_review(transcript_path.parent, original_text, structured_cleaned)
    for warning in warnings:
        print(f"Warning: correction review: {warning}", flush=True)

    return cleaned_path

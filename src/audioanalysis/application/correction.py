"""Correction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from audioanalysis.core.contexts import context_by_id
from audioanalysis.core.ports import DEFAULT_SERVICES, ModelRouter, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.core.transcript import (
    ContextClassification,
    TranscriptQualityError,
    TranscriptRejectedError,
)
from audioanalysis.processing.context_classification import classify_context_local
from audioanalysis.processing.correction import correct_transcript_local
from audioanalysis.processing.quality import (
    MIN_CORRECTION_TRANSCRIPT_CHARS,
    apply_transcript_structure,
    looks_like_failed_transcription,
    sanitize_asr_transcript,
    transcript_sanitization_enabled,
)


@dataclass(frozen=True)
class CorrectionResult:
    cleaned_path: Path
    classification: ContextClassification


def correct_transcript_file(
    transcript_path: Path,
    *,
    language: str | None = None,
    conversation_context: str | None = None,
    config_path: Path | None = None,
    cleaned_path: Path | None = None,
    model_manager: ModelRouter | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> CorrectionResult:
    transcript = transcript_path.read_text(encoding="utf-8").strip()
    if not transcript:
        raise TranscriptQualityError(f"Transcript is empty: {transcript_path}")

    if transcript_sanitization_enabled(settings=settings):
        transcript = sanitize_asr_transcript(transcript)
        if not transcript:
            raise TranscriptRejectedError(
                f"Zurückgewiesen: nach ASR-Bereinigung kein Text " f"({transcript_path.name})."
            )
        cleaned_length = len(transcript)
        if cleaned_length < MIN_CORRECTION_TRANSCRIPT_CHARS:
            raise TranscriptRejectedError(
                f"Zurückgewiesen: Transkript zu kurz für Korrektur "
                f"({cleaned_length} Zeichen, Mindestlänge "
                f"{MIN_CORRECTION_TRANSCRIPT_CHARS})."
            )
        if looks_like_failed_transcription(transcript):
            raise TranscriptRejectedError(
                "Zurückgewiesen: Transkript wirkt wie fehlerhafte ASR-Wiederholung "
                "(nach Bereinigung unbrauchbar)."
            )

    transcript = apply_transcript_structure(transcript, settings=settings)

    classification = classify_context_local(
        transcript,
        config_path=config_path,
        model_manager=model_manager,
        settings=settings,
        services=services,
    )
    if classification.is_failure:
        raise TranscriptQualityError(
            f"Transcript classified as '{classification.label}' ({classification.context_id})."
        )

    context = context_by_id(
        services.prompts.load_context_config(config_path, settings=settings)["contexts"]
    )[classification.context_id]
    print(f"Kontext: {classification.label} ({classification.context_id})", flush=True)
    json_path = transcript_path.parent / "transcript.json"
    services.storage.save_context_classification(
        transcript_path.parent,
        classification,
        json_path=json_path if json_path.is_file() else None,
    )
    cleaned = correct_transcript_local(
        transcript=transcript,
        context=context,
        language=language,
        conversation_context=conversation_context,
        config_path=config_path,
        model_manager=model_manager,
        settings=settings,
        services=services,
    )
    raw_for_review = transcript
    cleaned = apply_transcript_structure(cleaned, settings=settings)
    resolved_cleaned_path = cleaned_path or services.storage.cleaned_transcript_path_for(
        transcript_path
    )
    resolved_cleaned_path.write_text(cleaned + "\n", encoding="utf-8")
    warnings = services.storage.write_correction_review(
        transcript_path.parent, raw_for_review, cleaned
    )
    for warning in warnings:
        print(f"Warnung: Korrektur-Review: {warning}", flush=True)
    return CorrectionResult(cleaned_path=resolved_cleaned_path, classification=classification)

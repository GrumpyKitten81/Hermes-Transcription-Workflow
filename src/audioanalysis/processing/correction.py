"""Transcript correction via local LLM, reusing the context prompt config."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from audioanalysis.core.ports import DEFAULT_SERVICES, ModelRouter, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.processing.correction_quality import (
    correction_chunk_chars,
    correction_max_chunks,
    verify_chunked_correction_length,
    verify_single_pass_correction_length,
)
from audioanalysis.processing.correction_retry import (
    _is_chunk_truncation_error,
    _resolve_unexpected_repetition,
    correct_transcript_segment_with_retry,
)
from audioanalysis.processing.segments import split_transcript_for_correction

if TYPE_CHECKING:
    from audioanalysis.core.models import LlmModelConfig


from audioanalysis.core.chunking import (
    DEFAULT_MIN_CHUNK_CHARS,
)
from audioanalysis.core.transcript import (
    TranscriptContext,
    TranscriptQualityError,
)


def _correct_transcript_chunked(
    transcript: str,
    context: TranscriptContext,
    language: str | None,
    conversation_context: str | None,
    config_path: Path | None,
    *,
    chunk_size: int,
    model: LlmModelConfig | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> str:
    chunks = split_transcript_for_correction(transcript, chunk_size)
    max_chunks = correction_max_chunks(settings=settings)
    if max_chunks and len(chunks) > max_chunks:
        raise TranscriptQualityError(
            "Chunked transcript correction would exceed the configured chunk limit.\n"
            f"  Required chunks: {len(chunks)}\n"
            f"  TRANSCRIPT_CORRECTION_MAX_CHUNKS: {max_chunks}\n"
            "Increase TRANSCRIPT_CORRECTION_CHUNK_CHARS or raise TRANSCRIPT_CORRECTION_MAX_CHUNKS."
        )

    print(
        f"Korrigiere Transkript in {len(chunks)} Abschnitten "
        f"(max. {chunk_size} Zeichen pro Abschnitt)...",
        flush=True,
    )
    cleaned_chunks = []
    for index, chunk in enumerate(chunks, start=1):
        print(f"  Abschnitt {index}/{len(chunks)}...", flush=True)
        cleaned_chunks.append(
            correct_transcript_segment_with_retry(
                transcript=chunk,
                context=context,
                language=language,
                conversation_context=conversation_context,
                config_path=config_path,
                chunking=True,
                segment_index=index,
                total_segments=len(chunks),
                model=model,
                settings=settings,
                services=services,
            )
        )
    cleaned = "\n\n".join(cleaned_chunks).strip()
    verify_chunked_correction_length(transcript, cleaned)
    cleaned, _ = _resolve_unexpected_repetition(
        transcript,
        cleaned,
        repetition_retry=True,
    )
    return cleaned


def correct_transcript_local(
    transcript: str,
    context: TranscriptContext,
    language: str | None,
    conversation_context: str | None,
    config_path: Path | None = None,
    *,
    model: LlmModelConfig | None = None,
    model_manager: ModelRouter | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> str:
    if model is None and model_manager is not None:
        model = model_manager.model_for_step("correct_transcript")
    chunk_size = correction_chunk_chars(model, settings=settings)
    chunks = split_transcript_for_correction(transcript, chunk_size)
    if len(chunks) == 1:
        cleaned = correct_transcript_segment_with_retry(
            transcript=transcript,
            context=context,
            language=language,
            conversation_context=conversation_context,
            config_path=config_path,
            chunking=False,
            model=model,
            settings=settings,
            services=services,
        )
        verify_single_pass_correction_length(transcript, cleaned)
        cleaned, _ = _resolve_unexpected_repetition(
            transcript,
            cleaned,
            repetition_retry=True,
        )
        return cleaned

    try:
        return _correct_transcript_chunked(
            transcript,
            context,
            language,
            conversation_context,
            config_path,
            chunk_size=chunk_size,
            model=model,
            settings=settings,
            services=services,
        )
    except TranscriptQualityError as exc:
        if not _is_chunk_truncation_error(exc):
            raise
        reduced_chunk_size = max(DEFAULT_MIN_CHUNK_CHARS, chunk_size // 2)
        if reduced_chunk_size >= chunk_size:
            raise
        print(
            "Gesamtkorrektur wirkt verkürzt; erneuter Versuch mit "
            f"{reduced_chunk_size} Zeichen pro Abschnitt...",
            flush=True,
        )
        return _correct_transcript_chunked(
            transcript,
            context,
            language,
            conversation_context,
            config_path,
            chunk_size=reduced_chunk_size,
            model=model,
            settings=settings,
            services=services,
        )

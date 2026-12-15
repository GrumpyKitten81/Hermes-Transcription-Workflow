"""Correction retry."""

from __future__ import annotations

from pathlib import Path

from audioanalysis.core.contexts import format_context_correction_prompt
from audioanalysis.core.llm import LocalModelError, is_local_model_timeout_error
from audioanalysis.core.models import LlmModelConfig
from audioanalysis.core.ports import DEFAULT_SERVICES, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.core.transcript import (
    TranscriptContext,
    TranscriptQualityError,
)
from audioanalysis.processing.correction_prompts import (
    CORRECTION_SYSTEM_PROMPT,
    MIN_CHUNK_LENGTH_CHECK_CHARS,
    REPETITION_RETRY_INSTRUCTION,
)
from audioanalysis.processing.correction_quality import (
    correction_max_tokens,
    verify_chunk_correction_length,
    verify_correction_output_capacity,
)
from audioanalysis.processing.quality import (
    has_unexpected_repeated_text_block,
    looks_like_correction_prompt_echo,
    remove_unexpected_repeated_passages,
)


def _retry_min_half_chars(chunk_len: int) -> int:
    return min(MIN_CHUNK_LENGTH_CHECK_CHARS, max(250, chunk_len // 4))


def _split_chunk_for_retry(chunk: str) -> tuple[str, str]:
    min_half = _retry_min_half_chars(len(chunk))
    midpoint = len(chunk) // 2
    split_at = chunk.rfind("\n\n", 0, midpoint)
    if split_at <= 0:
        split_at = chunk.rfind("\n", 0, midpoint)
    if split_at <= 0:
        split_at = midpoint
    first = chunk[:split_at].strip()
    second = chunk[split_at:].strip()
    if len(first) < min_half or len(second) < min_half:
        split_at = midpoint
        first = chunk[:split_at].strip()
        second = chunk[split_at:].strip()
    if len(first) < min_half or len(second) < min_half:
        raise TranscriptQualityError(
            "Transcript correction chunk is too small to retry after length truncation."
        )
    return first, second


def _is_length_truncation_error(exc: LocalModelError) -> bool:
    return "finish_reason=length" in str(exc)


def _is_chunk_truncation_error(exc: TranscriptQualityError) -> bool:
    message = str(exc).lower()
    return "chunk correction looks truncated" in message or "chunked correction" in message


def _build_correction_user_prompt(
    transcript: str,
    context: TranscriptContext,
    language: str | None,
    conversation_context: str | None,
    config_path: Path | None,
    *,
    slim: bool,
    repetition_retry: bool = False,
    segment_index: int | None = None,
    total_segments: int | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> str:
    config = services.prompts.load_context_config(config_path, settings=settings)
    parts: list[str] = []
    if slim:
        parts.append(context.correction_prompt)
    else:
        parts.extend([config["correction_base_prompt"], format_context_correction_prompt(context)])
    if conversation_context:
        parts.append(f"Kontextinformationen zum Gespräch:\n{conversation_context}")
    if language:
        parts.append(f"Erkannte Sprache: {language}")
    parts.append(f"Kontext: {context.label}")
    if segment_index is not None and total_segments is not None:
        parts.append(
            f"Dies ist Abschnitt {segment_index} von {total_segments}. "
            "Korrigiere nur diesen Abschnitt; keine Zusammenfassung und keine Übergänge ergänzen. "
            "Behalte innerhalb dieses Abschnitts die Satzreihenfolge des "
            "Eingangstranskripts exakt bei."
        )
    if repetition_retry:
        parts.append(REPETITION_RETRY_INSTRUCTION)
    parts.append(f"Transkript:\n{transcript}")
    return "\n\n".join(parts)


def _complete_correction_segment(
    transcript: str,
    context: TranscriptContext,
    language: str | None,
    conversation_context: str | None,
    config_path: Path | None,
    *,
    chunking: bool,
    slim: bool,
    repetition_retry: bool = False,
    segment_index: int | None = None,
    total_segments: int | None = None,
    model: LlmModelConfig | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> str:
    user_prompt = _build_correction_user_prompt(
        transcript,
        context,
        language,
        conversation_context,
        config_path,
        slim=slim,
        repetition_retry=repetition_retry,
        segment_index=segment_index,
        total_segments=total_segments,
        settings=settings,
        services=services,
    )
    cleaned = services.text.complete_text(
        CORRECTION_SYSTEM_PROMPT,
        user_prompt,
        model=model,
        operation="correct_transcript",
        reasoning_effort=None,
        max_tokens=correction_max_tokens(chunking=chunking, model=model, settings=settings),
        extra={
            "transcript_chars": len(transcript),
            "context_id": context.id,
            "context_label": context.label,
            "terms_count": len(context.terms),
            "chunking": chunking,
            "segment_index": segment_index,
            "total_segments": total_segments,
            "slim_prompt": slim,
            "repetition_retry": repetition_retry,
        },
        settings=settings,
        diagnostics=services.diagnostics,
    )
    if not cleaned:
        raise TranscriptQualityError("Transcript correction returned empty text.")
    return cleaned


def _split_and_retry_truncated_segment(
    transcript: str,
    context: TranscriptContext,
    language: str | None,
    conversation_context: str | None,
    config_path: Path | None,
    *,
    segment_index: int | None,
    total_segments: int | None,
    reason: str,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> str:
    first, second = _split_chunk_for_retry(transcript)
    print(f"  {reason}", flush=True)
    cleaned_first = correct_transcript_segment_with_retry(
        transcript=first,
        context=context,
        language=language,
        conversation_context=conversation_context,
        config_path=config_path,
        chunking=True,
        segment_index=segment_index,
        total_segments=total_segments,
        settings=settings,
        services=services,
    )
    cleaned_second = correct_transcript_segment_with_retry(
        transcript=second,
        context=context,
        language=language,
        conversation_context=conversation_context,
        config_path=config_path,
        chunking=True,
        segment_index=segment_index,
        total_segments=total_segments,
        settings=settings,
        services=services,
    )
    return f"{cleaned_first}\n\n{cleaned_second}".strip()


def correct_transcript_segment_with_retry(
    transcript: str,
    context: TranscriptContext,
    language: str | None,
    conversation_context: str | None,
    config_path: Path | None = None,
    *,
    chunking: bool,
    segment_index: int | None = None,
    total_segments: int | None = None,
    model: LlmModelConfig | None = None,
    timeout_retried: bool = False,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> str:
    try:
        return correct_transcript_segment_local(
            transcript=transcript,
            context=context,
            language=language,
            conversation_context=conversation_context,
            config_path=config_path,
            chunking=chunking,
            segment_index=segment_index,
            total_segments=total_segments,
            model=model,
            settings=settings,
            services=services,
        )
    except LocalModelError as exc:
        if is_local_model_timeout_error(exc) and not timeout_retried:
            print("  LLM-Timeout, erneuter Versuch...", flush=True)
            return correct_transcript_segment_with_retry(
                transcript=transcript,
                context=context,
                language=language,
                conversation_context=conversation_context,
                config_path=config_path,
                chunking=chunking,
                segment_index=segment_index,
                total_segments=total_segments,
                model=model,
                timeout_retried=True,
                settings=settings,
                services=services,
            )
        if not _is_length_truncation_error(exc):
            raise
        return _split_and_retry_truncated_segment(
            transcript,
            context,
            language,
            conversation_context,
            config_path,
            segment_index=segment_index,
            total_segments=total_segments,
            reason="Abschnitt wegen Ausgabelimit halbiert und erneut korrigiert...",
            settings=settings,
            services=services,
        )
    except TranscriptQualityError as exc:
        if not _is_chunk_truncation_error(exc):
            raise
        return _split_and_retry_truncated_segment(
            transcript,
            context,
            language,
            conversation_context,
            config_path,
            segment_index=segment_index,
            total_segments=total_segments,
            reason="Abschnitt wegen Verkürzung halbiert und erneut korrigiert...",
            settings=settings,
            services=services,
        )


def _resolve_unexpected_repetition(
    source: str,
    cleaned: str,
    *,
    repetition_retry: bool,
) -> tuple[str, bool]:
    if not has_unexpected_repeated_text_block(source, cleaned):
        return cleaned, False
    if not repetition_retry:
        return cleaned, True

    stripped = remove_unexpected_repeated_passages(source, cleaned)
    if stripped != cleaned and not has_unexpected_repeated_text_block(source, stripped):
        print("  Unerwartete Wiederholung per Nachbearbeitung entfernt.", flush=True)
        return stripped, False
    raise TranscriptQualityError(
        "Transcript correction still contains a repeated passage after retry."
    )


def correct_transcript_segment_local(
    transcript: str,
    context: TranscriptContext,
    language: str | None,
    conversation_context: str | None,
    config_path: Path | None = None,
    *,
    chunking: bool,
    segment_index: int | None = None,
    total_segments: int | None = None,
    repetition_retry: bool = False,
    model: LlmModelConfig | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> str:
    verify_correction_output_capacity(len(transcript), chunking=chunking, settings=settings)
    cleaned = _complete_correction_segment(
        transcript=transcript,
        context=context,
        language=language,
        conversation_context=conversation_context,
        config_path=config_path,
        chunking=chunking,
        slim=False,
        repetition_retry=repetition_retry,
        segment_index=segment_index,
        total_segments=total_segments,
        model=model,
        settings=settings,
        services=services,
    )
    if looks_like_correction_prompt_echo(cleaned):
        print(
            "  Prompt-Echo erkannt, erneuter Versuch mit schlankem Prompt...",
            flush=True,
        )
        cleaned = _complete_correction_segment(
            transcript=transcript,
            context=context,
            language=language,
            conversation_context=conversation_context,
            config_path=config_path,
            chunking=chunking,
            slim=True,
            repetition_retry=repetition_retry,
            segment_index=segment_index,
            total_segments=total_segments,
            settings=settings,
            services=services,
        )
        if looks_like_correction_prompt_echo(cleaned):
            raise TranscriptQualityError(
                "Transcript correction returned prompt text instead of cleaned transcript."
            )
    cleaned, needs_retry = _resolve_unexpected_repetition(
        transcript,
        cleaned,
        repetition_retry=repetition_retry,
    )
    if needs_retry:
        return correct_transcript_segment_local(
            transcript=transcript,
            context=context,
            language=language,
            conversation_context=conversation_context,
            config_path=config_path,
            chunking=chunking,
            segment_index=segment_index,
            total_segments=total_segments,
            repetition_retry=True,
            model=model,
            settings=settings,
            services=services,
        )
    verify_chunk_correction_length(transcript, cleaned)
    return cleaned

"""Correction quality."""

from __future__ import annotations

from audioanalysis.core.chunking import (
    configured_or_derived_chunk_chars,
    derive_correction_chunk_chars,
    local_model_max_tokens,
)
from audioanalysis.core.llm_options import local_model_effective_context_length
from audioanalysis.core.models import LlmModelConfig
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.core.transcript import (
    TranscriptQualityError,
)
from audioanalysis.processing.correction_prompts import (
    CHARS_PER_OUTPUT_TOKEN_ESTIMATE,
    MIN_CHUNK_LENGTH_CHECK_CHARS,
    MIN_CHUNK_OUTPUT_RATIO,
    MIN_CHUNKED_AGGREGATE_OUTPUT_RATIO,
    MIN_SINGLE_PASS_OUTPUT_RATIO,
)


def correction_chunk_chars(
    model: LlmModelConfig | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> int:
    if model is not None:
        return model.correction_chunk_chars()
    return configured_or_derived_chunk_chars(
        "TRANSCRIPT_CORRECTION_CHUNK_CHARS",
        derive=derive_correction_chunk_chars,
        context_length=local_model_effective_context_length(settings=settings),
        max_tokens=local_model_max_tokens(settings=settings),
        settings=settings,
    )


def correction_max_chunks(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    configured = settings.get("TRANSCRIPT_CORRECTION_MAX_CHUNKS", "").strip()
    if not configured:
        return 0
    return max(1, int(configured))


def correction_max_tokens(
    *,
    chunking: bool,
    model: LlmModelConfig | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> int:
    configured = settings.get("TRANSCRIPT_CORRECTION_MAX_TOKENS", "").strip()
    if configured:
        return max(512, int(configured))
    if model is not None:
        return model.resolved_max_tokens
    if chunking:
        return local_model_max_tokens(settings=settings)
    return local_model_max_tokens(settings=settings)


def estimate_correction_output_tokens(transcript_chars: int) -> int:
    return max(1, transcript_chars // CHARS_PER_OUTPUT_TOKEN_ESTIMATE)


def verify_correction_output_capacity(
    transcript_chars: int, *, chunking: bool, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> None:
    max_tokens = correction_max_tokens(chunking=chunking, settings=settings)
    estimated_tokens = estimate_correction_output_tokens(transcript_chars)
    if estimated_tokens <= max_tokens:
        return
    if chunking:
        raise TranscriptQualityError(
            "Transcript segment is too long for the configured correction output limit.\n"
            f"  Estimated output tokens: {estimated_tokens}\n"
            f"  Configured max_tokens: {max_tokens}\n"
            "Reduce TRANSCRIPT_CORRECTION_CHUNK_CHARS or raise TRANSCRIPT_CORRECTION_MAX_TOKENS."
        )
    raise TranscriptQualityError(
        "Transcript is too long for single-pass correction with the current output limit.\n"
        f"  Transcript chars: {transcript_chars}\n"
        f"  Estimated output tokens: {estimated_tokens}\n"
        f"  Configured max_tokens: {max_tokens}\n"
        "Enable chunked correction with TRANSCRIPT_CORRECTION_CHUNK_CHARS "
        "or raise LOCAL_MODEL_MAX_TOKENS / TRANSCRIPT_CORRECTION_MAX_TOKENS."
    )


def verify_single_pass_correction_length(transcript: str, cleaned: str) -> None:
    """Detect likely silent truncation after a single-pass correction."""
    if len(transcript) < 2000:
        return
    ratio = len(cleaned) / len(transcript)
    if ratio >= MIN_SINGLE_PASS_OUTPUT_RATIO:
        return
    raise TranscriptQualityError(
        "Transcript correction looks truncated after single-pass correction.\n"
        f"  Input chars: {len(transcript)}\n"
        f"  Output chars: {len(cleaned)}\n"
        f"  Output ratio: {ratio:.1%}\n"
        "Reduce TRANSCRIPT_CORRECTION_CHUNK_CHARS or verify the local LLM output limit."
    )


def verify_chunk_correction_length(transcript: str, cleaned: str) -> None:
    """Detect likely silent truncation after correcting one chunk."""
    if len(transcript) < MIN_CHUNK_LENGTH_CHECK_CHARS:
        return
    ratio = len(cleaned) / len(transcript)
    if ratio >= MIN_CHUNK_OUTPUT_RATIO:
        return
    raise TranscriptQualityError(
        "Transcript chunk correction looks truncated.\n"
        f"  Input chars: {len(transcript)}\n"
        f"  Output chars: {len(cleaned)}\n"
        f"  Output ratio: {ratio:.1%}\n"
        "Reduce TRANSCRIPT_CORRECTION_CHUNK_CHARS or verify the local LLM output limit."
    )


def verify_chunked_correction_length(transcript: str, cleaned: str) -> None:
    """Detect likely silent truncation after joining chunked correction output."""
    if len(transcript) < 2000:
        return
    ratio = len(cleaned) / len(transcript)
    if ratio >= MIN_CHUNKED_AGGREGATE_OUTPUT_RATIO:
        return
    raise TranscriptQualityError(
        "Transcript correction looks truncated after chunked correction.\n"
        f"  Input chars: {len(transcript)}\n"
        f"  Output chars: {len(cleaned)}\n"
        f"  Output ratio: {ratio:.1%}\n"
        "Reduce TRANSCRIPT_CORRECTION_CHUNK_CHARS or verify the local LLM output limit."
    )

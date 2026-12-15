"""Transcript analyzer using a local OpenAI-compatible model."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from audioanalysis.core.llm_options import local_model_effective_context_length
from audioanalysis.core.ports import DEFAULT_SERVICES, ModelRouter, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.processing.prompts import build_analysis_prompts

if TYPE_CHECKING:
    from audioanalysis.core.models import LlmModelConfig

from audioanalysis.core.chunking import (
    configured_or_derived_chunk_chars,
    derive_analysis_chunk_chars,
    local_model_max_tokens,
)
from audioanalysis.processing.segments import split_transcript_for_correction


class AnalysisError(RuntimeError):
    """Raised when transcript analysis fails."""


def analysis_chunk_chars(
    model: LlmModelConfig | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> int:
    if model is not None:
        return model.analysis_chunk_chars()
    return configured_or_derived_chunk_chars(
        "ANALYSIS_CHUNK_CHARS",
        derive=derive_analysis_chunk_chars,
        context_length=local_model_effective_context_length(settings=settings),
        max_tokens=local_model_max_tokens(settings=settings),
        settings=settings,
    )


def analysis_max_chunks(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    configured = settings.get("ANALYSIS_MAX_CHUNKS", "").strip()
    if not configured:
        return 0
    return max(1, int(configured))


def split_transcript_for_analysis(
    transcript: str,
    model: LlmModelConfig | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> list[str]:
    chunk_size = analysis_chunk_chars(model, settings=settings)
    if chunk_size <= 0 or len(transcript) <= chunk_size:
        return [transcript]

    chunks = split_transcript_for_correction(transcript, chunk_size)
    max_chunks = analysis_max_chunks(settings=settings)
    if max_chunks > 0 and len(chunks) > max_chunks:
        raise AnalysisError(
            "Chunked transcript analysis would exceed the configured chunk limit.\n"
            f"  Required chunks: {len(chunks)}\n"
            f"  ANALYSIS_MAX_CHUNKS: {max_chunks}\n"
            "Increase ANALYSIS_CHUNK_CHARS or raise ANALYSIS_MAX_CHUNKS."
        )
    return chunks


def merge_analysis_reports(parts: list[str]) -> str:
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0].strip()
    return "\n\n".join(
        f"# Abschnitt {index}\n\n{part.strip()}" for index, part in enumerate(parts, start=1)
    )


def analyze_transcript_segment(
    transcript: str,
    config_path: Path | None = None,
    transcript_context_id: str | None = None,
    *,
    segment_index: int | None = None,
    total_segments: int | None = None,
    chunking: bool = False,
    model: LlmModelConfig | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> str:
    system_prompt, user_prompt = build_analysis_prompts(
        transcript,
        transcript_context_id=transcript_context_id,
        segment_index=segment_index,
        total_segments=total_segments,
        template=services.prompts.load_analysis_template(config_path, settings=settings),
    )
    extra: dict[str, object] = {
        "source_transcript_chars": len(transcript),
        "chunking": chunking,
    }
    if transcript_context_id:
        extra["transcript_context_id"] = transcript_context_id
    if segment_index is not None:
        extra["segment_index"] = segment_index
    if total_segments is not None:
        extra["total_segments"] = total_segments
    return services.text.complete_text(
        system_prompt,
        user_prompt,
        model=model,
        operation="analyze_transcript",
        reasoning_effort=None,
        extra=extra,
        settings=settings,
        diagnostics=services.diagnostics,
    )


def analyze_transcript(
    transcript: str,
    config_path: Path | None = None,
    transcript_context_id: str | None = None,
    *,
    model_manager: ModelRouter | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> str:
    model = model_manager.model_for_step("analyze_transcript") if model_manager else None
    chunks = split_transcript_for_analysis(transcript, model, settings=settings, services=services)
    if len(chunks) == 1:
        return analyze_transcript_segment(
            transcript,
            config_path=config_path,
            transcript_context_id=transcript_context_id,
            model=model,
            settings=settings,
            services=services,
        )

    print(
        f"Analysiere Transkript in {len(chunks)} Abschnitten "
        f"(max. {analysis_chunk_chars(model, settings=settings)} "
        "Zeichen pro Abschnitt)...",
        flush=True,
    )
    parts: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        print(f"  Abschnitt {index}/{len(chunks)}...", flush=True)
        parts.append(
            analyze_transcript_segment(
                chunk,
                config_path=config_path,
                transcript_context_id=transcript_context_id,
                segment_index=index,
                total_segments=len(chunks),
                model=model,
                chunking=True,
                settings=settings,
                services=services,
            )
        )
    return merge_analysis_reports(parts)

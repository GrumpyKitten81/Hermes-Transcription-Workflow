"""
Folder classification for cleaned transcripts (target-system sorting).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from audioanalysis.core.llm import LocalModelError
from audioanalysis.core.llm_options import local_model_name
from audioanalysis.core.ports import DEFAULT_SERVICES, ModelRouter, Services
from audioanalysis.core.requirement_budget import requirements_chunk_chars
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.core.settings_flags import setting_flag
from audioanalysis.core.taxonomy import (
    FolderTaxonomyConfigError,
    build_folder_classification_result,
    merge_folder_classifications,
)
from audioanalysis.processing.context_classification import classification_sample_chars
from audioanalysis.processing.json_response import parse_llm_json_with_repair
from audioanalysis.processing.prompts import build_folder_classification_prompts
from audioanalysis.processing.quality import classification_sample, transcript_sanitization_enabled
from audioanalysis.processing.segments import split_transcript_for_correction

if TYPE_CHECKING:
    from audioanalysis.core.models import LlmModelConfig

DEFAULT_FOLDER_CLASSIFICATION_MAX_TOKENS = 4096
DEFAULT_FOLDER_CLASSIFICATION_SAMPLE_CHARS = 12000


def folder_classification_max_tokens(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    configured = settings.get("FOLDER_CLASSIFICATION_MAX_TOKENS", "").strip()
    if not configured:
        return DEFAULT_FOLDER_CLASSIFICATION_MAX_TOKENS
    return max(256, int(configured))


def folder_classification_sample_chars(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    configured = settings.get("FOLDER_CLASSIFICATION_SAMPLE_CHARS", "").strip()
    if not configured:
        sample = classification_sample_chars(settings=settings)
        return (
            min(sample, DEFAULT_FOLDER_CLASSIFICATION_SAMPLE_CHARS)
            if sample
            else (DEFAULT_FOLDER_CLASSIFICATION_SAMPLE_CHARS)
        )
    return max(1000, int(configured))


def folder_classification_chunk_chars(
    model: LlmModelConfig | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> int:
    configured = settings.get("FOLDER_CLASSIFICATION_CHUNK_CHARS", "").strip()
    if configured:
        return max(2000, int(configured))
    if model is not None:
        return model.requirements_chunk_chars()

    return requirements_chunk_chars(settings=settings)


def folder_classification_max_chunks(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    configured = settings.get("FOLDER_CLASSIFICATION_MAX_CHUNKS", "").strip()
    if not configured:
        return 0
    return max(1, int(configured))


def pipeline_folder_classification_enabled(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> bool:
    raw = settings.get("PIPELINE_FOLDER_CLASSIFICATION_ENABLED", "true").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def should_run_folder_classification(
    transcript_context_id: str,
    *,
    is_failure: bool = False,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> bool:
    if not pipeline_folder_classification_enabled(settings=settings):
        return False
    if is_failure or transcript_context_id == "unklar":
        return False
    return True


def _transcript_for_classification(
    transcript: str, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> str:
    sample_chars = folder_classification_sample_chars(settings=settings)
    if transcript_sanitization_enabled(settings=settings):
        return classification_sample(transcript, sample_chars)
    return transcript[:sample_chars]


def split_transcript_for_folder_classification(
    transcript: str,
    model: LlmModelConfig | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> list[str]:
    chunk_size = folder_classification_chunk_chars(model, settings=settings)
    if chunk_size <= 0 or len(transcript) <= chunk_size:
        return [_transcript_for_classification(transcript, settings=settings)]

    chunks = split_transcript_for_correction(transcript, chunk_size)
    max_chunks = folder_classification_max_chunks(settings=settings)
    if max_chunks > 0 and len(chunks) > max_chunks:
        raise FolderTaxonomyConfigError(
            "Transcript requires more folder-classification chunks than configured.\n"
            f"  Required chunks: {len(chunks)}\n"
            f"  FOLDER_CLASSIFICATION_MAX_CHUNKS: {max_chunks}"
        )
    return chunks


def _is_length_truncation_error(exc: LocalModelError) -> bool:
    return "finish_reason=length" in str(exc)


def _split_chunk_for_retry(transcript: str) -> tuple[str, str]:
    midpoint = len(transcript) // 2
    split_at = transcript.rfind("\n\n", 0, midpoint)
    if split_at <= 0:
        split_at = transcript.rfind("\n", 0, midpoint)
    if split_at <= 0:
        split_at = midpoint

    first = transcript[:split_at].strip()
    second = transcript[split_at:].strip()
    min_half = min(500, max(100, len(transcript) // 4))
    if len(first) < min_half or len(second) < min_half:
        first = transcript[:midpoint].strip()
        second = transcript[midpoint:].strip()
    if len(first) < min_half or len(second) < min_half:
        raise FolderTaxonomyConfigError(
            "Folder classification chunk is too small to retry after length truncation."
        )
    return first, second


def _classify_folders_single(
    transcript: str,
    config_path: Path | None = None,
    *,
    segment_index: int | None = None,
    total_segments: int | None = None,
    chunking: bool = False,
    model: LlmModelConfig | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> dict[str, Any]:
    system_prompt, user_prompt = build_folder_classification_prompts(
        transcript,
        segment_index=segment_index,
        total_segments=total_segments,
        template=services.prompts.load_folder_template(config_path, settings=settings),
    )
    response_text = services.text.complete_json(
        system_prompt,
        user_prompt,
        model=model,
        operation="classify_transcript_folders",
        max_tokens=folder_classification_max_tokens(settings=settings),
        extra={
            "transcript_chars": len(transcript),
            "chunking": chunking,
            "segment_index": segment_index,
            "total_segments": total_segments,
        },
        settings=settings,
        diagnostics=services.diagnostics,
    )
    payload = parse_llm_json_with_repair(
        response_text, model=model, settings=settings, services=services
    )
    config = services.prompts.load_folder_taxonomy_config(config_path, settings=settings)
    raw = payload.get("folder_classification", payload)
    return build_folder_classification_result(raw, config, settings=settings)


def _classify_folders_with_retry(
    transcript: str,
    config_path: Path | None = None,
    *,
    segment_index: int | None = None,
    total_segments: int | None = None,
    chunking: bool = False,
    model: LlmModelConfig | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> dict[str, Any]:
    try:
        return _classify_folders_single(
            transcript,
            config_path=config_path,
            segment_index=segment_index,
            total_segments=total_segments,
            chunking=chunking,
            model=model,
            settings=settings,
            services=services,
        )
    except LocalModelError as exc:
        if not _is_length_truncation_error(exc):
            raise
        first, second = _split_chunk_for_retry(transcript)
        print(
            "    Antwort abgeschnitten; wiederhole den Abschnitt "
            f"in zwei Teilen ({len(first)} + {len(second)} Zeichen)..."
        )
        config = services.prompts.load_folder_taxonomy_config(config_path, settings=settings)
        classifications = [
            _classify_folders_with_retry(
                part,
                config_path=config_path,
                segment_index=segment_index,
                total_segments=total_segments,
                chunking=True,
                model=model,
                settings=settings,
                services=services,
            )
            for part in (first, second)
        ]
        merged_labels = [{"labels": item["labels"]} for item in classifications]
        return merge_folder_classifications(merged_labels, config, settings=settings)


def classify_transcript_folders(
    transcript: str,
    config_path: Path | None = None,
    *,
    model_manager: ModelRouter | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> dict[str, Any]:
    model = (
        model_manager.model_for_step("classify_transcript_folders")
        if model_manager is not None
        else None
    )
    config = services.prompts.load_folder_taxonomy_config(config_path, settings=settings)
    chunks = split_transcript_for_folder_classification(
        transcript, model, settings=settings, services=services
    )
    if len(chunks) == 1:
        return _classify_folders_with_retry(
            chunks[0], config_path=config_path, model=model, settings=settings, services=services
        )

    chunk_limit = folder_classification_chunk_chars(model, settings=settings)
    print(
        f"Klassifiziere Zielordner in {len(chunks)} Abschnitten "
        f"(max. {chunk_limit} Zeichen pro Abschnitt)..."
    )
    segment_classifications: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks, start=1):
        print(f"  Abschnitt {index}/{len(chunks)}...")
        segment_text = (
            _transcript_for_classification(chunk, settings=settings)
            if not chunking_full_transcript(settings=settings)
            else chunk
        )
        segment_classifications.append(
            _classify_folders_with_retry(
                segment_text,
                config_path=config_path,
                segment_index=index,
                total_segments=len(chunks),
                chunking=True,
                model=model,
                settings=settings,
                services=services,
            )
        )
    merged = merge_folder_classifications(
        [{"labels": item["labels"]} for item in segment_classifications], config, settings=settings
    )
    return merged


def chunking_full_transcript(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> bool:
    return setting_flag("FOLDER_CLASSIFICATION_FULL_CHUNK_TEXT", settings=settings)


def classify_folders_from_transcript(
    transcript: str,
    *,
    transcript_context_id: str,
    source_file: str | None = None,
    config_path: Path | None = None,
    model_manager: ModelRouter | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> dict[str, Any]:
    result = classify_transcript_folders(
        transcript,
        config_path=config_path,
        model_manager=model_manager,
        settings=settings,
        services=services,
    )
    model_name = local_model_name(settings=settings)
    if model_manager is not None:
        model_name = model_manager.model_for_step("classify_transcript_folders").model

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "transcript_context_id": transcript_context_id,
        "source_file": source_file,
        **result,
    }

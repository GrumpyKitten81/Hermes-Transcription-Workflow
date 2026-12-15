"""Requirements extraction from cleaned business transcripts via local LLM."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from audioanalysis.core.llm import LocalModelError
from audioanalysis.core.llm_options import local_model_name
from audioanalysis.core.ports import DEFAULT_SERVICES, ModelRouter, Services
from audioanalysis.core.requirement_budget import requirements_chunk_chars, requirements_max_chunks
from audioanalysis.core.requirements import (
    RequirementsConfigError,
    merge_requirements,
    merge_topic_classifications,
    validate_requirements_payload,
)
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.processing.prompts import (
    build_requirements_extraction_prompts,
    build_topic_classification_prompts,
)

if TYPE_CHECKING:
    from audioanalysis.core.models import LlmModelConfig
from audioanalysis.processing.json_response import parse_llm_json_with_repair
from audioanalysis.processing.segments import split_transcript_for_correction

DEFAULT_REQUIREMENTS_CLASSIFICATION_MAX_TOKENS = 4096
DEFAULT_REQUIREMENTS_EXTRACTION_MAX_TOKENS = 8192


def _positive_setting_int(
    name: str, default: int, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> int:
    configured = settings.get(name, "").strip()
    if not configured:
        return default
    try:
        value = int(configured)
    except ValueError as exc:
        raise RequirementsConfigError(f"{name} must be an integer.") from exc
    if value <= 0:
        raise RequirementsConfigError(f"{name} must be greater than zero.")
    return value


def requirements_classification_max_tokens(
    *, settings: RuntimeSettings = DEFAULT_SETTINGS, services: Services = DEFAULT_SERVICES
) -> int:
    return _positive_setting_int(
        "REQUIREMENTS_CLASSIFICATION_MAX_TOKENS",
        DEFAULT_REQUIREMENTS_CLASSIFICATION_MAX_TOKENS,
        settings=settings,
    )


def requirements_extraction_max_tokens(
    *, settings: RuntimeSettings = DEFAULT_SETTINGS, services: Services = DEFAULT_SERVICES
) -> int:
    return _positive_setting_int(
        "REQUIREMENTS_EXTRACTION_MAX_TOKENS",
        DEFAULT_REQUIREMENTS_EXTRACTION_MAX_TOKENS,
        settings=settings,
    )


TOPIC_CLASSIFICATION_FILENAME = "topic_classification.json"


def split_transcript_for_requirements(
    transcript: str,
    model: LlmModelConfig | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> list[str]:
    chunk_size = (
        model.requirements_chunk_chars()
        if model is not None
        else requirements_chunk_chars(settings=settings)
    )
    if chunk_size <= 0 or len(transcript) <= chunk_size:
        return [transcript]

    chunks = split_transcript_for_correction(transcript, chunk_size)
    max_chunks = requirements_max_chunks(settings=settings)
    if max_chunks > 0 and len(chunks) > max_chunks:
        raise RequirementsConfigError(
            "Transcript requires more requirement chunks than configured.\n"
            f"  Required chunks: {len(chunks)}\n"
            f"  REQUIREMENTS_MAX_CHUNKS: {max_chunks}\n"
            "Increase REQUIREMENTS_CHUNK_CHARS or raise REQUIREMENTS_MAX_CHUNKS."
        )
    return chunks


def _classify_requirement_topics_single(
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
    system_prompt, user_prompt = build_topic_classification_prompts(
        transcript,
        segment_index=segment_index,
        total_segments=total_segments,
        template=services.prompts.load_requirements_template(config_path, settings=settings),
    )
    response_text = services.text.complete_json(
        system_prompt,
        user_prompt,
        model=model,
        operation="classify_requirement_topics",
        max_tokens=requirements_classification_max_tokens(settings=settings, services=services),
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
    config = services.prompts.load_requirements_config(config_path, settings=settings)
    return validate_requirements_payload(
        {"topic_classification": payload.get("topic_classification", payload), "requirements": []},
        config["topics"],
    )["topic_classification"]


def _split_requirement_chunk_for_retry(transcript: str) -> tuple[str, str]:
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
        raise RequirementsConfigError(
            "Requirements chunk is too small to retry after length truncation."
        )
    return first, second


def _is_length_truncation_error(exc: LocalModelError) -> bool:
    return "finish_reason=length" in str(exc)


def _classify_requirement_topics_with_retry(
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
        return _classify_requirement_topics_single(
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
        first, second = _split_requirement_chunk_for_retry(transcript)
        print(
            "    Antwort abgeschnitten; wiederhole den Abschnitt "
            f"in zwei Teilen ({len(first)} + {len(second)} Zeichen)..."
        )
        config = services.prompts.load_requirements_config(config_path, settings=settings)
        classifications = [
            _classify_requirement_topics_with_retry(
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
        return merge_topic_classifications(classifications, config["topics"])


def classify_requirement_topics(
    transcript: str,
    config_path: Path | None = None,
    *,
    model_manager: ModelRouter | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> dict[str, Any]:
    model = model_manager.model_for_step("classify_requirement_topics") if model_manager else None
    chunks = split_transcript_for_requirements(transcript, model, settings=settings)
    if len(chunks) == 1:
        return _classify_requirement_topics_with_retry(
            transcript, config_path=config_path, model=model, settings=settings, services=services
        )

    chunk_limit = (
        model.requirements_chunk_chars() if model else requirements_chunk_chars(settings=settings)
    )
    print(
        f"Klassifiziere Themen in {len(chunks)} Abschnitten "
        f"(max. {chunk_limit} Zeichen pro Abschnitt)..."
    )
    config = services.prompts.load_requirements_config(config_path, settings=settings)
    classifications: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks, start=1):
        print(f"  Abschnitt {index}/{len(chunks)}...")
        classifications.append(
            _classify_requirement_topics_with_retry(
                chunk,
                config_path=config_path,
                segment_index=index,
                total_segments=len(chunks),
                chunking=True,
                model=model,
                settings=settings,
                services=services,
            )
        )
    return merge_topic_classifications(classifications, config["topics"])


def _extract_requirements_single(
    transcript: str,
    topic_classification: dict[str, Any],
    config_path: Path | None = None,
    *,
    segment_index: int | None = None,
    total_segments: int | None = None,
    chunking: bool = False,
    model: LlmModelConfig | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> list[dict[str, Any]]:
    topics_present = topic_classification.get("topics_present", [])
    system_prompt, user_prompt = build_requirements_extraction_prompts(
        transcript,
        topic_classification,
        segment_index=segment_index,
        total_segments=total_segments,
        template=services.prompts.load_requirements_template(config_path, settings=settings),
    )
    response_text = services.text.complete_json(
        system_prompt,
        user_prompt,
        model=model,
        operation="extract_requirements",
        max_tokens=requirements_extraction_max_tokens(settings=settings, services=services),
        extra={
            "transcript_chars": len(transcript),
            "topics_present_count": len(topics_present),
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
    config = services.prompts.load_requirements_config(config_path, settings=settings)
    validated = validate_requirements_payload(payload, config["topics"])
    return validated["requirements"]


def _extract_requirements_with_retry(
    transcript: str,
    topic_classification: dict[str, Any],
    config_path: Path | None = None,
    *,
    segment_index: int | None = None,
    total_segments: int | None = None,
    chunking: bool = False,
    model: LlmModelConfig | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> list[dict[str, Any]]:
    try:
        return _extract_requirements_single(
            transcript,
            topic_classification,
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
        first, second = _split_requirement_chunk_for_retry(transcript)
        print(
            "    Antwort abgeschnitten; wiederhole den Abschnitt "
            f"in zwei Teilen ({len(first)} + {len(second)} Zeichen)..."
        )
        requirement_lists = [
            _extract_requirements_with_retry(
                part,
                topic_classification,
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
        return merge_requirements(requirement_lists)


def extract_requirements(
    transcript: str,
    topic_classification: dict[str, Any],
    config_path: Path | None = None,
    *,
    model_manager: ModelRouter | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> list[dict[str, Any]]:
    topics_present = topic_classification.get("topics_present", [])
    if not topics_present:
        return []

    model = model_manager.model_for_step("extract_requirements") if model_manager else None
    chunks = split_transcript_for_requirements(transcript, model, settings=settings)
    if len(chunks) == 1:
        return _extract_requirements_with_retry(
            transcript,
            topic_classification,
            config_path=config_path,
            model=model,
            settings=settings,
            services=services,
        )

    chunk_limit = (
        model.requirements_chunk_chars() if model else requirements_chunk_chars(settings=settings)
    )
    print(
        f"Extrahiere Anforderungen in {len(chunks)} Abschnitten "
        f"(max. {chunk_limit} Zeichen pro Abschnitt)..."
    )
    requirement_lists: list[list[dict[str, Any]]] = []
    for index, chunk in enumerate(chunks, start=1):
        print(f"  Abschnitt {index}/{len(chunks)}...")
        requirement_lists.append(
            _extract_requirements_with_retry(
                chunk,
                topic_classification,
                config_path=config_path,
                segment_index=index,
                total_segments=len(chunks),
                chunking=True,
                model=model,
                settings=settings,
                services=services,
            )
        )
    return merge_requirements(requirement_lists)


def extract_requirements_from_transcript(
    transcript: str,
    *,
    transcript_context_id: str,
    source_file: str | None = None,
    config_path: Path | None = None,
    topic_classification: dict[str, Any] | None = None,
    model_manager: ModelRouter | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> dict[str, Any]:
    if topic_classification is None:
        topic_classification = classify_requirement_topics(
            transcript,
            config_path=config_path,
            model_manager=model_manager,
            settings=settings,
            services=services,
        )
    requirements = extract_requirements(
        transcript,
        topic_classification,
        config_path=config_path,
        model_manager=model_manager,
        settings=settings,
        services=services,
    )
    model_name = local_model_name(settings=settings)
    if model_manager is not None:
        model_name = model_manager.model_for_step("extract_requirements").model

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "transcript_context_id": transcript_context_id,
        "source_file": source_file,
        "topic_classification": topic_classification,
        "requirements": requirements,
    }


def should_extract_requirements(
    transcript_context_id: str,
    config_path: Path | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> bool:
    config = services.prompts.load_requirements_config(config_path, settings=settings)
    return transcript_context_id == config["trigger_context_id"]

"""
Context classification and correction for noisy speech transcripts.
"""

from __future__ import annotations

from pathlib import Path

from audioanalysis.core.contexts import (
    build_context_list_for_classification,
    context_by_id,
    format_context_correction_prompt,
    parse_classified_context_id,
)
from audioanalysis.core.ports import DEFAULT_SERVICES, Services
from audioanalysis.core.responses import extract_response_text
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.core.transcript import (
    ContextClassification,
    PreprocessedTranscript,
    TranscriptContext,
    TranscriptQualityError,
)
from audioanalysis.processing.quality import apply_transcript_structure


def resolve_preprocess_model(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str:
    return settings.get(
        "OPENAI_PREPROCESS_MODEL",
        settings.get("OPENAI_TEXT_MODEL", "gpt-4o-mini"),
    )


def classify_transcript_context(
    transcript: str,
    api_key: str,
    config_path: Path | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> ContextClassification:
    config = services.prompts.load_context_config(config_path, settings=settings)
    contexts: list[TranscriptContext] = config["contexts"]
    context_list = build_context_list_for_classification(contexts)
    prompt_template = config["classification_prompt"]
    prompt = (
        f"{prompt_template.format(context_list=context_list)}\n\n"
        "Transcript:\n"
        f"{transcript[:12000]}"
    )
    response = services.text.create_response(
        model=resolve_preprocess_model(settings=settings),
        input=prompt,
        api_key=api_key,
        max_output_tokens=32,
        settings=settings,
    )
    response_text = extract_response_text(response)
    context_id = parse_classified_context_id(response_text, contexts)
    if not context_id:
        raise TranscriptQualityError(
            "Could not classify transcript context; model returned no valid context id."
        )

    context = context_by_id(contexts)[context_id]
    return ContextClassification(
        context_id=context.id,
        label=context.label,
        is_failure=context.is_failure,
    )


def correct_transcript(
    transcript: str,
    context: TranscriptContext,
    language: str,
    api_key: str,
    config_path: Path | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> str:
    config = services.prompts.load_context_config(config_path, settings=settings)
    prompt = (
        f"{config['correction_base_prompt']}\n\n"
        f"{format_context_correction_prompt(context)}\n\n"
        f"Detected language: {language}\n"
        f"Context: {context.label}\n\n"
        "Transcript:\n"
        f"{transcript}"
    )
    response = services.text.create_response(
        model=resolve_preprocess_model(settings=settings),
        input=prompt,
        api_key=api_key,
        max_output_tokens=int(settings.get("OPENAI_PREPROCESS_MAX_OUTPUT_TOKENS", "16000")),
        settings=settings,
    )
    cleaned = extract_response_text(response).strip()
    if not cleaned:
        raise TranscriptQualityError("Transcript correction returned empty text.")
    return cleaned


def preprocess_transcript(
    *,
    transcript: str,
    language: str,
    output_dir: Path,
    transcript_path: Path,
    json_path: Path,
    api_key: str,
    config_path: Path | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> PreprocessedTranscript:
    del output_dir  # reserved for future artifacts such as classification logs
    config = services.prompts.load_context_config(config_path, settings=settings)
    contexts = context_by_id(config["contexts"])

    structured_transcript = apply_transcript_structure(transcript, settings=settings)
    classification = classify_transcript_context(
        structured_transcript,
        api_key=api_key,
        config_path=config_path,
        settings=settings,
        services=services,
    )
    if classification.is_failure:
        raise TranscriptQualityError(
            f"Transcript classified as '{classification.label}' ({classification.context_id})."
        )

    context = contexts[classification.context_id]
    cleaned_text = correct_transcript(
        transcript=structured_transcript,
        context=context,
        language=language,
        api_key=api_key,
        config_path=config_path,
        settings=settings,
        services=services,
    )
    cleaned_path = services.storage.save_preprocessed_transcript(
        transcript_path=transcript_path,
        json_path=json_path,
        original_text=structured_transcript,
        cleaned_text=cleaned_text,
        classification=classification,
        settings=settings,
    )
    structured_cleaned = apply_transcript_structure(cleaned_text, settings=settings)
    return PreprocessedTranscript(
        original_text=structured_transcript,
        cleaned_text=structured_cleaned,
        cleaned_path=cleaned_path,
        context_id=classification.context_id,
        context_label=classification.label,
    )

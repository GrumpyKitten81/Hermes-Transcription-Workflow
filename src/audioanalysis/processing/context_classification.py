"""Context classification."""

from __future__ import annotations

from pathlib import Path

from audioanalysis.core.contexts import (
    build_context_list_for_classification,
    context_by_id,
    parse_classified_context_id,
)
from audioanalysis.core.models import LlmModelConfig
from audioanalysis.core.ports import DEFAULT_SERVICES, ModelRouter, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.core.transcript import (
    ContextClassification,
    TranscriptContext,
    TranscriptQualityError,
)
from audioanalysis.processing.correction_prompts import (
    CLASSIFICATION_SYSTEM_PROMPT,
    DEFAULT_CLASSIFICATION_SAMPLE_CHARS,
)
from audioanalysis.processing.quality import (
    classification_sample,
    transcript_sanitization_enabled,
)


def classification_sample_chars(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    configured = settings.get("TRANSCRIPT_CLASSIFICATION_SAMPLE_CHARS", "").strip()
    if not configured:
        return DEFAULT_CLASSIFICATION_SAMPLE_CHARS
    return max(1000, int(configured))


def classification_max_tokens(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int | None:
    configured = settings.get("TRANSCRIPT_CLASSIFICATION_MAX_TOKENS", "").strip()
    if not configured:
        return None
    return max(64, int(configured))


def classify_context_local(
    transcript: str,
    config_path: Path | None = None,
    *,
    model: LlmModelConfig | None = None,
    model_manager: ModelRouter | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> ContextClassification:
    if model is None and model_manager is not None:
        model = model_manager.model_for_step("classify_context")
    config = services.prompts.load_context_config(config_path, settings=settings)
    contexts: list[TranscriptContext] = config["contexts"]
    sample_chars = classification_sample_chars(settings=settings)
    sample_text = (
        classification_sample(transcript, sample_chars)
        if transcript_sanitization_enabled(settings=settings)
        else transcript[:sample_chars]
    )
    prompt = (
        f"{config['classification_prompt'].format(context_list=build_context_list_for_classification(contexts))}\n\n"
        "Transcript:\n"
        f"{sample_text}"
    )
    response_text = services.text.complete_text(
        CLASSIFICATION_SYSTEM_PROMPT,
        prompt,
        model=model,
        operation="classify_context",
        reasoning_effort=None,
        max_tokens=classification_max_tokens(settings=settings),
        extra={
            "transcript_chars": len(transcript),
            "classification_sample_chars": min(len(transcript), sample_chars),
        },
        settings=settings,
        diagnostics=services.diagnostics,
    )
    context_id = parse_classified_context_id(response_text, contexts)
    if not context_id:
        raise TranscriptQualityError(
            "Could not classify transcript context; local model returned no valid context id."
        )
    context = context_by_id(contexts)[context_id]
    return ContextClassification(
        context_id=context.id,
        label=context.label,
        is_failure=context.is_failure,
    )

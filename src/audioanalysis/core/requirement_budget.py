"""Transcript budgets shared by requirements, tags and folder classification."""

from audioanalysis.core.chunking import (
    configured_or_derived_chunk_chars,
    derive_requirements_chunk_chars,
)
from audioanalysis.core.llm_options import local_model_effective_context_length
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def requirements_chunk_chars(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    return configured_or_derived_chunk_chars(
        "REQUIREMENTS_CHUNK_CHARS",
        derive=derive_requirements_chunk_chars,
        context_length=local_model_effective_context_length(settings=settings),
        settings=settings,
    )


def requirements_max_chunks(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    configured = settings.get("REQUIREMENTS_MAX_CHUNKS", "").strip()
    if not configured:
        return 0
    return max(1, int(configured))

"""
Keyword tagging and short summary for cleaned transcripts (``tags.json``).

Feeds the cross-recording search index (see ``catalog.py``).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from audioanalysis.core.llm_options import local_model_name
from audioanalysis.core.ports import DEFAULT_SERVICES, ModelRouter, Services
from audioanalysis.core.requirement_budget import requirements_chunk_chars
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.processing.json_response import parse_llm_json_with_repair
from audioanalysis.processing.segments import split_transcript_for_correction

if TYPE_CHECKING:
    from audioanalysis.core.models import LlmModelConfig

TAGS_FILENAME = "tags.json"
TAGGING_STEP = "tag_transcript"
TAGS_SCHEMA_VERSION = 1
DEFAULT_TAGGING_MAX_TOKENS = 12000

LIST_FIELDS: tuple[tuple[str, int], ...] = (
    ("keywords", 12),
    ("persons", 30),
    ("projects", 20),
    ("systems", 30),
    ("decisions", 5),
    ("action_items", 8),
)


def pipeline_tagging_enabled(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> bool:
    raw = settings.get("PIPELINE_TAGGING_ENABLED", "true").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def should_run_tagging(
    *, is_failure: bool = False, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> bool:
    return pipeline_tagging_enabled(settings=settings) and not is_failure


def tagging_max_tokens(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    configured = settings.get("TAGGING_MAX_TOKENS", "").strip()
    if not configured:
        return DEFAULT_TAGGING_MAX_TOKENS
    return max(256, int(configured))


def tagging_chunk_chars(
    model: LlmModelConfig | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> int:
    configured = settings.get("TAGGING_CHUNK_CHARS", "").strip()
    if configured:
        return max(2000, int(configured))
    if model is not None:
        return model.requirements_chunk_chars()

    return requirements_chunk_chars(settings=settings)


def _fill(template: str, values: dict[str, str]) -> str:
    # str.replace instead of str.format: transcripts may contain braces.
    result = template
    for key, value in values.items():
        result = result.replace("{" + key + "}", value)
    return result


def _clean_str(value: Any, *, max_len: int = 2000) -> str:
    if value is None:
        return ""
    text = " ".join(str(value).split())
    return text[:max_len]


def _clean_list(value: Any, *, limit: int, lowercase: bool = False) -> list[str]:
    if isinstance(value, str):
        value = [part for part in value.replace(";", ",").split(",")]
    if not isinstance(value, list):
        return []
    seen: set[str] = set()
    items: list[str] = []
    for raw in value:
        item = _clean_str(raw, max_len=300).strip(" .,-")
        if lowercase and not (item.isupper() and len(item) <= 6):
            item = item.lower()
        key = item.casefold()
        if not item or key in seen:
            continue
        seen.add(key)
        items.append(item)
        if len(items) >= limit:
            break
    return items


def normalize_tags(payload: dict[str, Any]) -> dict[str, Any]:
    """Coerce an LLM payload into the stable ``tags`` schema."""
    raw = payload.get("tags", payload) if isinstance(payload, dict) else {}
    if not isinstance(raw, dict):
        raw = {}
    tags: dict[str, Any] = {
        "title": _clean_str(raw.get("title"), max_len=120),
        "summary": _clean_str(raw.get("summary"), max_len=1500),
    }
    for field, limit in LIST_FIELDS:
        tags[field] = _clean_list(raw.get(field), limit=limit, lowercase=field == "keywords")
    return tags


def _resolve_model(model_manager: ModelRouter | None) -> LlmModelConfig | None:
    return model_manager.model_for_step(TAGGING_STEP) if model_manager else None


def _complete(
    system_prompt: str,
    user_prompt: str,
    *,
    model: LlmModelConfig | None,
    extra: dict[str, Any],
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> dict[str, Any]:
    response_text = services.text.complete_json(
        system_prompt,
        user_prompt,
        model=model,
        operation=TAGGING_STEP,
        max_tokens=tagging_max_tokens(settings=settings),
        extra=extra,
        settings=settings,
        diagnostics=services.diagnostics,
    )
    return normalize_tags(
        parse_llm_json_with_repair(response_text, model=model, settings=settings, services=services)
    )


def tag_transcript(
    transcript: str,
    *,
    context_label: str = "",
    folder: str = "",
    config_path: Path | None = None,
    model_manager: ModelRouter | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> dict[str, Any]:
    """Return normalized tags for a transcript (chunked + merged when long)."""
    config = services.prompts.load_tagging_config(config_path, settings=settings)
    model = _resolve_model(model_manager)
    base_values = {
        "context": context_label or "unbekannt",
        "folder": folder or "unbekannt",
        "example": config["_example"],
    }

    chunk_size = tagging_chunk_chars(model, settings=settings)
    if chunk_size <= 0 or len(transcript) <= chunk_size:
        chunks = [transcript]
    else:
        chunks = split_transcript_for_correction(transcript, chunk_size)

    partials: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks, start=1):
        segment_note = f" (Abschnitt {index} von {len(chunks)})" if len(chunks) > 1 else ""
        if len(chunks) > 1:
            print(f"  Verschlagwortung Abschnitt {index}/{len(chunks)}...")
        user_prompt = _fill(
            config["user_prompt"],
            {**base_values, "segment_note": segment_note, "transcript": chunk},
        )
        partials.append(
            _complete(
                config["system_prompt"],
                user_prompt,
                model=model,
                extra={
                    "transcript_chars": len(chunk),
                    "segment_index": index,
                    "total_segments": len(chunks),
                },
                settings=settings,
                services=services,
            )
        )

    if len(partials) == 1:
        return partials[0]

    merge_prompt = _fill(
        config["merge_prompt"],
        {
            "example": config["_example"],
            "partials": json.dumps(partials, ensure_ascii=False, indent=2),
        },
    )
    return _complete(
        config["system_prompt"],
        merge_prompt,
        model=model,
        extra={"merge_segments": len(partials)},
        settings=settings,
        services=services,
    )


def build_tags_document(
    tags: dict[str, Any],
    *,
    transcript_context_id: str,
    source_file: str | None,
    model_name: str,
) -> dict[str, Any]:
    return {
        "schema_version": TAGS_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "transcript_context_id": transcript_context_id,
        "source_file": source_file,
        "tags": tags,
    }


def tag_transcript_document(
    transcript: str,
    *,
    transcript_context_id: str,
    context_label: str = "",
    folder: str = "",
    source_file: str | None = None,
    config_path: Path | None = None,
    model_manager: ModelRouter | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> dict[str, Any]:
    tags = tag_transcript(
        transcript,
        context_label=context_label,
        folder=folder,
        config_path=config_path,
        model_manager=model_manager,
        settings=settings,
        services=services,
    )
    model = _resolve_model(model_manager)
    return build_tags_document(
        tags,
        transcript_context_id=transcript_context_id,
        source_file=source_file,
        model_name=model.model if model is not None else local_model_name(settings=settings),
    )

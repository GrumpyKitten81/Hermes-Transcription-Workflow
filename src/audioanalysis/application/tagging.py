"""Tagging."""

from __future__ import annotations

from pathlib import Path

from audioanalysis.config.profiles import load_run_profile, resolve_run_profile_path
from audioanalysis.config.routing import apply_llm_request_timeout_override
from audioanalysis.core.errors import TaggingError
from audioanalysis.core.ports import DEFAULT_SERVICES, ModelRouter, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.processing.tagging import tag_transcript_document


def tag_run_dir(
    run_dir: Path,
    *,
    model_manager: ModelRouter | None = None,
    update_meta: bool = True,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> Path:
    """Tag an existing run folder (used by CLI and archive backfill)."""
    cleaned = run_dir / "transcript_bereinigt.txt"
    if not cleaned.is_file():
        raise TaggingError(f"Kein bereinigtes Transkript in {run_dir}")
    transcript = cleaned.read_text(encoding="utf-8").strip()
    if not transcript:
        raise TaggingError(f"Bereinigtes Transkript ist leer: {cleaned}")
    context = services.storage.read_json(run_dir / "context_classification.json")
    folder = services.storage.read_json(run_dir / "folder_classification.json")
    data = tag_transcript_document(
        transcript,
        transcript_context_id=str(context.get("context_id", "")) or "unknown",
        context_label=str(context.get("context_label", "")),
        folder=str((folder.get("primary") or {}).get("folder", "")),
        source_file=str(cleaned),
        model_manager=model_manager,
        settings=settings,
        services=services,
    )
    path = services.storage.save_tags(data, run_dir)
    if update_meta:
        services.storage.apply_tags_to_meta(run_dir, data)
    return path


def create_model_router(
    profile_path: Path | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> ModelRouter:
    """Build a ProfileModelRouter the same way the pipeline does (run profile + timeouts)."""

    resolved = profile_path or resolve_run_profile_path(settings=settings)
    profile = apply_llm_request_timeout_override(
        load_run_profile(resolved, settings=settings), settings=settings
    )
    return services.text.create_router(profile, settings=settings)

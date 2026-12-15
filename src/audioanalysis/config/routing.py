"""
Resolve profile overrides and safe summaries without provider dependencies.
"""

from __future__ import annotations

from dataclasses import replace

from audioanalysis.core.models import RunProfile
from audioanalysis.core.ports import ModelRouter
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def apply_llm_request_timeout_override(
    profile: RunProfile, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> RunProfile:
    """Raise per-request timeouts on all slots, e.g. for shared LM Studio."""
    raw = settings.get("AUDIOANALYSIS_LLM_REQUEST_TIMEOUT", "").strip()
    if not raw:
        return profile
    try:
        timeout_seconds = max(30.0, float(raw))
    except ValueError as exc:
        raise ValueError(f"Invalid AUDIOANALYSIS_LLM_REQUEST_TIMEOUT: {raw!r}") from exc
    models = {
        slot_id: replace(config, timeout_seconds=timeout_seconds)
        for slot_id, config in profile.models.items()
    }
    return RunProfile(
        version=profile.version,
        provider=profile.provider,
        models=models,
        steps=dict(profile.steps),
        asr=profile.asr,
    )


def apply_step_overrides(profile: RunProfile, overrides: list[str]) -> RunProfile:
    if not overrides:
        return profile
    steps = dict(profile.steps)
    for entry in overrides:
        if "=" not in entry:
            raise ValueError(f"Invalid --model-slot value '{entry}'. Expected format: step=slot_id")
        step, slot_id = entry.split("=", 1)
        step = step.strip()
        slot_id = slot_id.strip()
        if not step or not slot_id:
            raise ValueError(f"Invalid --model-slot value '{entry}'.")
        if slot_id not in profile.models:
            raise ValueError(f"Unknown model slot '{slot_id}' in override '{entry}'.")
        steps[step] = slot_id
    return RunProfile(
        version=profile.version,
        provider=profile.provider,
        models=profile.models,
        steps=steps,
        asr=profile.asr,
    )


def profile_summary(profile: RunProfile, manager: ModelRouter | None = None) -> dict:
    models: dict[str, dict] = {}
    for slot_id, config in profile.models.items():
        entry = config.to_meta_dict()
        if manager is not None and slot_id in manager.ready_slots():
            entry = manager.ready_slots()[slot_id].to_meta_dict()
        models[slot_id] = entry
    return {
        "version": profile.version,
        "provider": profile.provider,
        "asr": profile.asr.to_meta_dict(),
        "asr_engine": profile.asr_engine,
        "models": models,
        "steps": dict(profile.steps),
    }


def apply_asr_settings(profile: RunProfile, settings: RuntimeSettings) -> RuntimeSettings:
    values = {"LOCAL_ASR_ENGINE": profile.asr.engine}
    if profile.asr.model_path and not settings.get("WHISPER_MODEL_PATH", "").strip():
        values["WHISPER_MODEL_PATH"] = profile.asr.model_path
    if profile.asr.beam_size is not None:
        values["WHISPER_BEAM_SIZE"] = str(profile.asr.beam_size)
    return settings.with_values(values)

"""Audio."""

from __future__ import annotations

import platform

from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

TRANSCRIPTION_BACKENDS = {"cloud", "local"}

LOCAL_ASR_ENGINES = {"whisper_cpp", "mlx_whisper"}


def resolve_transcription_backend(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str:
    backend = settings.get("TRANSCRIPTION_BACKEND", "cloud").strip().lower()
    if backend not in TRANSCRIPTION_BACKENDS:
        supported = ", ".join(sorted(TRANSCRIPTION_BACKENDS))
        raise ValueError(f"Unsupported TRANSCRIPTION_BACKEND: {backend}. Use one of: {supported}.")
    return backend


def default_local_asr_engine() -> str:
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "mlx_whisper"
    return "whisper_cpp"


def resolve_local_asr_engine(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str:
    engine = settings.get("LOCAL_ASR_ENGINE", default_local_asr_engine()).strip().lower()
    if engine not in LOCAL_ASR_ENGINES:
        supported = ", ".join(sorted(LOCAL_ASR_ENGINES))
        raise ValueError(f"Unsupported LOCAL_ASR_ENGINE: {engine}. Use one of: {supported}.")
    return engine


def resolve_local_asr_engine_override(
    engine: str | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> str:
    """Resolve a per-call engine override with the usual validation."""
    if engine is None:
        return resolve_local_asr_engine(settings=settings)
    resolved = engine.strip().lower()
    if resolved not in LOCAL_ASR_ENGINES:
        supported = ", ".join(sorted(LOCAL_ASR_ENGINES))
        raise ValueError(f"Unsupported LOCAL_ASR_ENGINE: {resolved}. Use one of: {supported}.")
    return resolved


def resolve_model_name(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str:
    """Return the OpenAI model to use, honoring the OPENAI_MODEL override."""
    return settings.get("OPENAI_MODEL", "gpt-4o-transcribe")

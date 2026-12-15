"""
Core transcription utilities for the Hermes-Transcription-Workflow project.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from audioanalysis.adapters.asr.chunking import split_audio_to_chunks
from audioanalysis.core.audio import (
    resolve_local_asr_engine_override,
    resolve_model_name,
    resolve_transcription_backend,
)
from audioanalysis.core.language import normalize_language
from audioanalysis.core.ports import ArtifactLayout
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.infrastructure.audio_cache import get_chunks_dir
from audioanalysis.infrastructure.ffmpeg import (
    probe_audio_duration_seconds,
)
from audioanalysis.infrastructure.http import create_transcription


def transcribe_chunk(
    chunk_path: Path,
    api_key: str,
    lang_code: str | None,
    model_name: str,
    *,
    backend: str | None = None,
    local_output_dir: Path | None = None,
    local_asr_engine: str | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> dict:
    """Transcribe a single audio chunk using the configured backend."""
    resolved_backend = backend or resolve_transcription_backend(settings=settings)
    if resolved_backend == "local":
        engine = resolve_local_asr_engine_override(local_asr_engine, settings=settings)
        if engine == "mlx_whisper":
            from audioanalysis.adapters.asr.mlx import transcribe_chunk_mlx

            return transcribe_chunk_mlx(
                chunk_path, lang_code=lang_code, output_dir=local_output_dir, settings=settings
            )

        from audioanalysis.adapters.asr.whisper_cpp import transcribe_chunk_local

        return transcribe_chunk_local(chunk_path, lang_code=lang_code, settings=settings)

    return create_transcription(
        file_path=chunk_path,
        model=model_name,
        api_key=api_key,
        language=lang_code,
        response_format="json",
        settings=settings,
    )


def transcribe_audio(
    audio_path: Path,
    language: str,
    output_dir: Path,
    start_time: Optional[float],
    end_time: Optional[float],
    api_key: str,
    *,
    layout: ArtifactLayout | None = None,
    backend: str | None = None,
    model_name: str | None = None,
    allow_auto_language_for_cloud: bool = False,
    fail_fast: bool = False,
    local_asr_engine: str | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> List[dict]:
    """
    Transcribe an audio file using the configured backend.
    Automatically splits long files into chunks if needed.
    """
    backend = backend or resolve_transcription_backend(settings=settings)
    model_name = model_name or resolve_model_name(settings=settings)
    language, lang_code = normalize_language(language)
    if lang_code == "auto" and backend != "local" and not allow_auto_language_for_cloud:
        raise ValueError("Language AUTO requires TRANSCRIPTION_BACKEND=local.")
    resolved_local_engine = (
        resolve_local_asr_engine_override(local_asr_engine, settings=settings)
        if backend == "local"
        else None
    )
    backend_lang_code = None if lang_code == "auto" and backend != "local" else lang_code

    print(f"Transcribing file: {audio_path}")
    print(f"Backend: {backend}")
    if backend == "local":
        print(f"Local ASR engine: {resolved_local_engine}")
    print(f"Language: {language} ({lang_code})")
    if backend == "cloud":
        print(f"Model: {model_name}")
    if start_time is not None or end_time is not None:
        print(
            "Time window: "
            f"{start_time if start_time is not None else 0}s - "
            f"{end_time if end_time is not None else 'end'}s"
        )
    elif backend == "local":
        from audioanalysis.adapters.asr.speech_bounds import (
            detect_effective_audio_end,
            trailing_silence_trim_enabled,
        )

        if trailing_silence_trim_enabled(settings=settings):
            detected_end = detect_effective_audio_end(audio_path, settings=settings)
            if detected_end is not None:
                end_time = detected_end
                print(
                    "Trailing silence trim: "
                    f"transcribing only first {detected_end:.1f}s "
                    f"of {probe_audio_duration_seconds(audio_path, settings=settings):.1f}s"
                )

    chunks_dir = get_chunks_dir(audio_path, output_dir, layout=layout)
    chunk_paths = split_audio_to_chunks(
        audio_path,
        chunks_dir,
        start_time,
        end_time,
        backend=backend,
        local_asr_engine=resolved_local_engine if backend == "local" else None,
        settings=settings,
    )

    transcriptions = []
    print(f"\nStarting transcription of {len(chunk_paths)} chunk(s)...")

    for i, chunk_path in enumerate(chunk_paths):
        chunk_name = chunk_path.name
        print(f"\n[{i+1}/{len(chunk_paths)}] Transcribing {chunk_name}...")

        try:
            transcription = transcribe_chunk(
                chunk_path=chunk_path,
                api_key=api_key,
                lang_code=backend_lang_code,
                model_name=model_name,
                backend=backend,
                local_output_dir=chunks_dir if backend == "local" else None,
                local_asr_engine=resolved_local_engine if backend == "local" else None,
                settings=settings,
            )
            text_value = transcription.get("text", "")
            entry = {
                "chunk_index": i,
                "chunk_name": chunk_name,
                "chunk_path": str(chunk_path),
                "text": text_value,
            }
            if backend == "local":
                entry["local_asr_engine"] = transcription.get(
                    "local_asr_engine",
                    transcription.get("asr_engine", resolved_local_engine),
                )
                entry["asr_model"] = transcription.get("asr_model")
                entry["asr_base_url"] = transcription.get("asr_base_url")
                entry["whisper_json"] = transcription.get("whisper_json")
                entry["segments_path"] = transcription.get("segments_path")
                entry["language"] = transcription.get("language")
            transcriptions.append(entry)
            print(f"Completed chunk {i+1}")
        except Exception as exc:  # noqa: BLE001
            print(f"Error transcribing chunk {i+1}: {str(exc)}")
            if fail_fast:
                raise RuntimeError(f"Transcription failed for {chunk_name}: {exc}") from exc
            transcriptions.append(
                {
                    "chunk_index": i,
                    "chunk_name": chunk_name,
                    "chunk_path": str(chunk_path),
                    "text": f"[ERROR: {str(exc)}]",
                }
            )

    return transcriptions

"""Chunking."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from audioanalysis.core.audio import (
    resolve_local_asr_engine_override,
    resolve_transcription_backend,
)
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.infrastructure.ffmpeg import (
    probe_audio_duration_seconds,
    run_ffmpeg_extract,
    run_ffmpeg_extract_wav,
    validate_time_parameters,
)

MAX_DURATION_SECONDS = 1400  # OpenAI limit for gpt-4o-transcribe

LOCAL_MAX_DURATION_SECONDS = 3600  # hard cap per local ASR chunk (thermal/memory safety)


def chunk_config_ms(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> tuple[int, int]:
    """Return chunk duration and overlap (in ms), configurable via environment variables."""
    chunk_minutes = int(settings.get("CHUNK_DURATION_MINUTES", "15"))
    overlap_minutes = int(settings.get("OVERLAP_MINUTES", "1"))
    return chunk_minutes * 60 * 1000, overlap_minutes * 60 * 1000


def local_chunk_config_ms(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> tuple[int, int]:
    """Return local whisper chunk duration and overlap (in ms)."""
    chunk_minutes = int(settings.get("LOCAL_CHUNK_DURATION_MINUTES", "10"))
    overlap_minutes = int(settings.get("OVERLAP_MINUTES", "1"))
    return chunk_minutes * 60 * 1000, overlap_minutes * 60 * 1000


def local_max_duration_seconds(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    return int(settings.get("LOCAL_MAX_DURATION_SECONDS", str(LOCAL_MAX_DURATION_SECONDS)))


def effective_chunk_duration_ms(chunk_duration_ms: int, max_duration_seconds: int) -> int:
    return min(chunk_duration_ms, int(max_duration_seconds * 1000))


def _safe_audio_duration_seconds(
    audio_path: Path, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> float | None:
    """Best-effort audio duration for metadata; never raises."""
    try:
        if not audio_path.is_file():
            return None
        return round(float(probe_audio_duration_seconds(audio_path, settings=settings)), 2)
    except Exception:  # noqa: BLE001
        return None


def split_audio_to_chunks(
    audio_path: Path,
    chunks_dir: Path,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    *,
    backend: str | None = None,
    local_asr_engine: str | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> List[Path]:
    """
    Split audio file into chunks with overlap.
    Optionally extract only a specific time window.
    """
    resolved_backend = backend or resolve_transcription_backend(settings=settings)
    use_local_wav = resolved_backend == "local"
    if use_local_wav:
        resolve_local_asr_engine_override(local_asr_engine, settings=settings)
    max_duration_seconds = (
        local_max_duration_seconds(settings=settings) if use_local_wav else MAX_DURATION_SECONDS
    )
    chunk_duration_ms, overlap_ms = (
        local_chunk_config_ms(settings=settings)
        if use_local_wav
        else chunk_config_ms(settings=settings)
    )
    effective_chunk_ms = effective_chunk_duration_ms(chunk_duration_ms, max_duration_seconds)
    split_threshold_seconds = (
        chunk_duration_ms / 1000 if use_local_wav else float(max_duration_seconds)
    )
    chunk_extension = ".wav" if use_local_wav else ".mp3"

    print("\nLoading audio file...")
    original_duration_seconds = probe_audio_duration_seconds(audio_path, settings=settings)
    original_duration_ms = int(original_duration_seconds * 1000)

    print(
        f"Original audio duration: {original_duration_seconds:.2f} seconds "
        f"({original_duration_seconds/60:.2f} minutes)"
    )

    validate_time_parameters(start_time, end_time, original_duration_seconds)

    extracted_audio_path: Optional[Path] = None
    if start_time is not None or end_time is not None:
        start_ms = int(start_time * 1000) if start_time is not None else 0
        end_ms = int(end_time * 1000) if end_time is not None else original_duration_ms

        print(f"\nExtracting time window: {start_ms/1000:.2f}s to {end_ms/1000:.2f}s")

        extracted_filename = f"extracted_{start_ms}_{end_ms}{chunk_extension}"
        extracted_audio_path = chunks_dir / extracted_filename

        if not extracted_audio_path.exists():
            print(f"Saving extracted segment to: {extracted_filename}")
            if use_local_wav:
                run_ffmpeg_extract_wav(
                    input_path=audio_path,
                    output_path=extracted_audio_path,
                    start_time=start_ms / 1000,
                    duration=(end_ms - start_ms) / 1000,
                    settings=settings,
                )
            else:
                run_ffmpeg_extract(
                    input_path=audio_path,
                    output_path=extracted_audio_path,
                    start_time=start_ms / 1000,
                    duration=(end_ms - start_ms) / 1000,
                    bitrate="128k",
                    settings=settings,
                )
        else:
            print(f"Extracted segment already exists: {extracted_filename}")

    duration_ms = end_ms - start_ms if extracted_audio_path else original_duration_ms
    duration_seconds = duration_ms / 1000
    source_audio_path = extracted_audio_path if extracted_audio_path else audio_path

    print(
        f"Processing audio duration: {duration_seconds:.2f} seconds "
        f"({duration_seconds/60:.2f} minutes)"
    )

    if duration_seconds <= split_threshold_seconds:
        print("Audio is short enough, no splitting needed.")
        if use_local_wav and extracted_audio_path is None:
            chunk_path = chunks_dir / f"chunk_0000{chunk_extension}"
            if chunk_path.exists():
                print(f"Chunk 0 already exists: {chunk_path.name}")
            else:
                run_ffmpeg_extract_wav(
                    input_path=source_audio_path,
                    output_path=chunk_path,
                    start_time=0.0,
                    duration=duration_seconds,
                    settings=settings,
                )
                print(f"Created chunk 0: {chunk_path.name} ({duration_seconds:.2f}s)")
            return [chunk_path]
        return [source_audio_path]

    chunk_paths: List[Path] = []
    chunk_index = 0
    start_ms = 0

    print(
        f"\nSplitting into {effective_chunk_ms/1000/60:.0f}-minute chunks "
        f"with {overlap_ms/1000/60:.0f}-minute overlap..."
    )

    while start_ms < duration_ms:
        end_ms = min(start_ms + effective_chunk_ms, duration_ms)
        chunk_filename = f"chunk_{chunk_index:04d}{chunk_extension}"
        chunk_path = chunks_dir / chunk_filename

        if chunk_path.exists():
            print(f"Chunk {chunk_index} already exists: {chunk_filename}")
        else:
            chunk_duration = (end_ms - start_ms) / 1000
            if use_local_wav:
                run_ffmpeg_extract_wav(
                    input_path=source_audio_path,
                    output_path=chunk_path,
                    start_time=start_ms / 1000,
                    duration=chunk_duration,
                    settings=settings,
                )
            else:
                run_ffmpeg_extract(
                    input_path=source_audio_path,
                    output_path=chunk_path,
                    start_time=start_ms / 1000,
                    duration=chunk_duration,
                    bitrate="128k",
                    settings=settings,
                )
            print(f"Created chunk {chunk_index}: {chunk_filename} ({chunk_duration:.2f}s)")

        chunk_paths.append(chunk_path)
        chunk_index += 1
        start_ms = end_ms - overlap_ms

        if end_ms >= duration_ms:
            break

    print(f"\nTotal chunks created: {len(chunk_paths)}")
    return chunk_paths

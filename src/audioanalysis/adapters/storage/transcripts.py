"""Transcripts."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import List

from audioanalysis.adapters.asr.chunking import _safe_audio_duration_seconds
from audioanalysis.adapters.storage.layout import RunOutputLayout
from audioanalysis.core.audio import (
    resolve_local_asr_engine_override,
    resolve_model_name,
    resolve_transcription_backend,
)
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.processing.quality import (
    apply_transcript_structure,
    sanitize_asr_transcript,
    transcript_sanitization_enabled,
)


def save_transcription(
    transcriptions: List[dict],
    audio_path: Path,
    language: str,
    output_dir: Path,
    *,
    layout: RunOutputLayout | None = None,
    backend: str | None = None,
    model_name: str | None = None,
    local_asr_engine: str | None = None,
    artifact: str = "default",
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> dict:
    """
    Save transcription results to text and JSON files and return their locations.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    combined_text = "\n\n".join(trans["text"] for trans in transcriptions).strip()

    if transcript_sanitization_enabled(settings=settings):
        sanitized = sanitize_asr_transcript(combined_text)
        if sanitized and sanitized != combined_text:
            print("ASR repetition cleanup: " f"{len(combined_text)} -> {len(sanitized)} characters")
            combined_text = sanitized
            for trans in transcriptions:
                trans["text"] = sanitize_asr_transcript(trans.get("text", ""))

    combined_text = apply_transcript_structure(combined_text, settings=settings)

    if layout is not None:
        layout.run_dir.mkdir(parents=True, exist_ok=True)
        if artifact == "default":
            text_output_path = layout.transcript_path
            json_output_path = layout.transcript_json_path
            chunks_transcript_dir = layout.chunk_transcripts_dir
        else:
            raise ValueError(f"Unsupported transcription artifact: {artifact}")
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        input_filename = audio_path.stem
        text_output_path = output_dir / f"{input_filename}_{language}_{timestamp}_transcript.txt"
        json_output_path = output_dir / f"{input_filename}_{language}_{timestamp}_detailed.json"
        chunks_transcript_dir = output_dir / f"{audio_path.stem}_chunks"

    text_output_path.write_text(combined_text, encoding="utf-8")
    print(f"\nCombined transcription saved to: {text_output_path}")

    backend = backend or resolve_transcription_backend(settings=settings)
    output_data = {
        "original_file": str(audio_path),
        "language": language,
        "timestamp": timestamp,
        "transcription_backend": backend,
        "total_chunks": len(transcriptions),
        "chunks": transcriptions,
        "combined_text": combined_text,
    }
    if layout is not None:
        output_data["recording_id"] = layout.recording_id
        output_data["run_id"] = layout.run_id
    audio_duration = _safe_audio_duration_seconds(audio_path, settings=settings)
    if audio_duration is not None:
        output_data["audio_duration_seconds"] = audio_duration
    if backend == "cloud":
        output_data["model"] = model_name or resolve_model_name(settings=settings)
    else:
        local_engine = resolve_local_asr_engine_override(local_asr_engine, settings=settings)
        output_data["local_asr_engine"] = local_engine
        if local_engine == "whisper_cpp":
            from audioanalysis.adapters.asr.whisper_cpp import resolve_whisper_model

            output_data["whisper_model"] = str(resolve_whisper_model(settings=settings))
            output_data["asr_model"] = str(resolve_whisper_model(settings=settings))
        else:
            if local_engine == "mlx_whisper":
                from audioanalysis.adapters.asr.mlx import resolve_mlx_whisper_model

                output_data["asr_model"] = resolve_mlx_whisper_model(settings=settings)
    json_output_path.write_text(
        json.dumps(output_data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Detailed output saved to: {json_output_path}")

    chunks_transcript_dir.mkdir(parents=True, exist_ok=True)
    for trans in transcriptions:
        chunk_file = chunks_transcript_dir / f"{trans['chunk_name']}.txt"
        chunk_file.write_text(trans["text"], encoding="utf-8")

    print(f"Individual chunk transcripts saved to: {chunks_transcript_dir}")
    total_chars = sum(len(t["text"]) for t in transcriptions)
    print("\nTranscription Summary:")
    print(f"Total chunks: {len(transcriptions)}")
    print(f"Total characters: {total_chars}")
    print(f"Language: {language}")
    preview = combined_text[:300]
    print("\nCombined Text Preview (first 300 chars):")
    print(preview + ("..." if len(combined_text) > 300 else ""))

    return {
        "text_path": text_output_path,
        "json_path": json_output_path,
        "chunk_dir": chunks_transcript_dir,
        "timestamp": timestamp,
    }

"""
Language detection helpers for the Termux workflow.
"""

from __future__ import annotations

import re
from pathlib import Path

from audioanalysis.core.audio import resolve_model_name, resolve_transcription_backend
from audioanalysis.core.detected_language import (
    LanguageDetection,
    normalize_detected_language,
    resolve_fallback_language,
)
from audioanalysis.core.language import normalize_language
from audioanalysis.core.responses import extract_response_text, extract_transcription_text
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.infrastructure.audio_cache import get_file_hash
from audioanalysis.infrastructure.ffmpeg import run_ffmpeg_extract
from audioanalysis.infrastructure.http import create_response, create_transcription


def extract_transcription_language(response: dict) -> str | None:
    return normalize_detected_language(response.get("language"))


def create_language_sample(
    audio_path: Path,
    output_dir: Path,
    sample_seconds: int = 45,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> Path:
    samples_dir = output_dir / "language_samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    sample_path = samples_dir / f"{audio_path.stem}_{get_file_hash(audio_path)}_sample.mp3"
    if sample_path.exists():
        return sample_path

    run_ffmpeg_extract(
        input_path=audio_path,
        output_path=sample_path,
        duration=max(1, sample_seconds),
        bitrate="96k",
        audio_filter="silenceremove=start_periods=1:start_duration=0.5:start_threshold=-50dB",
        settings=settings,
    )
    return sample_path


def classify_transcript_language(
    transcript: str, api_key: str, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> str | None:
    if not transcript.strip():
        return None

    model = settings.get(
        "OPENAI_LANGUAGE_MODEL",
        settings.get("OPENAI_TEXT_MODEL", "gpt-4o-mini"),
    )
    prompt = (
        "Classify the language of this transcript. Return exactly one token: "
        "DE, EN, ES, or UNKNOWN.\n\nTranscript:\n"
        f"{transcript[:4000]}"
    )
    response = create_response(
        model=model, input=prompt, api_key=api_key, max_output_tokens=16, settings=settings
    )
    text = extract_response_text(response).upper()
    for candidate in ("DE", "EN", "ES", "UNKNOWN"):
        if re.search(rf"\b{candidate}\b", text):
            return None if candidate == "UNKNOWN" else candidate
    return None


def detect_language_cloud(
    sample_path: Path,
    api_key: str,
    min_confidence: float,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> LanguageDetection:
    transcription = create_transcription(
        file_path=sample_path,
        model=resolve_model_name(settings=settings),
        api_key=api_key,
        response_format=settings.get("LANGUAGE_TRANSCRIPTION_RESPONSE_FORMAT", "json"),
        settings=settings,
    )

    sample_transcript = extract_transcription_text(transcription)
    metadata_language = extract_transcription_language(transcription)
    if metadata_language:
        _, iso_code = normalize_language(metadata_language)
        return LanguageDetection(
            language=metadata_language,
            iso_code=iso_code,
            confidence=1.0,
            sample_transcript=sample_transcript,
            source="transcription_metadata",
        )

    classified_language = classify_transcript_language(
        sample_transcript, api_key=api_key, settings=settings
    )
    confidence = 0.8 if classified_language else 0.0
    if not classified_language or confidence < min_confidence:
        fallback_language = resolve_fallback_language(settings=settings)
        _, iso_code = normalize_language(fallback_language)
        return LanguageDetection(
            language=fallback_language,
            iso_code=iso_code,
            confidence=0.0,
            sample_transcript=sample_transcript,
            source="fallback_default",
        )

    _, iso_code = normalize_language(classified_language)
    return LanguageDetection(
        language=classified_language,
        iso_code=iso_code,
        confidence=confidence,
        sample_transcript=sample_transcript,
        source="text_classifier",
    )


def detect_language_local(
    sample_path: Path, output_dir: Path, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> LanguageDetection:
    from audioanalysis.core.audio import resolve_local_asr_engine

    local_engine = resolve_local_asr_engine(settings=settings)
    if local_engine == "mlx_whisper":
        from audioanalysis.adapters.asr.mlx import (
            detect_language_mlx as run_local_language_detection,
        )
    else:
        from audioanalysis.adapters.asr.whisper_cpp import (
            detect_language_local as run_local_language_detection,
        )

    detected_language, sample_transcript = run_local_language_detection(
        sample_path, output_dir, settings=settings
    )
    if detected_language:
        _, iso_code = normalize_language(detected_language)
        return LanguageDetection(
            language=detected_language,
            iso_code=iso_code,
            confidence=0.9,
            sample_transcript=sample_transcript,
            source="whisper_local",
        )

    fallback_language = resolve_fallback_language(settings=settings)
    _, iso_code = normalize_language(fallback_language)
    return LanguageDetection(
        language=fallback_language,
        iso_code=iso_code,
        confidence=0.0,
        sample_transcript=sample_transcript,
        source="fallback_default",
    )


def detect_language(
    audio_path: Path,
    output_dir: Path,
    api_key: str,
    sample_seconds: int = 45,
    min_confidence: float = 0.6,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> LanguageDetection:
    sample_path = create_language_sample(
        audio_path, output_dir, sample_seconds=sample_seconds, settings=settings
    )

    if resolve_transcription_backend(settings=settings) == "local":
        return detect_language_local(sample_path, output_dir, settings=settings)

    return detect_language_cloud(
        sample_path, api_key=api_key, min_confidence=min_confidence, settings=settings
    )

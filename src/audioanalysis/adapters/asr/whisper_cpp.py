"""
Local transcription via whisper.cpp CLI.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from audioanalysis.config.asr import resolve_asr_settings
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.infrastructure.ffmpeg import find_ffmpeg_tools


class LocalTranscriptionError(RuntimeError):
    """Raised when whisper.cpp fails or returns invalid output."""


DEFAULT_WHISPER_TIMEOUT_SECONDS = 7200


@dataclass(frozen=True)
class WhisperResult:
    text: str
    language: str | None
    json_path: Path


def resolve_whisper_cli(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> Path:
    path = resolve_asr_settings(settings).executable
    if not path.is_file():
        raise LocalTranscriptionError(f"whisper-cli not found: {path}")
    return path


def resolve_whisper_model(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> Path:
    path = resolve_asr_settings(settings).model
    if not path.is_file():
        raise LocalTranscriptionError(f"Whisper model not found: {path}")
    return path


def resolve_whisper_threads(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    return resolve_asr_settings(settings).threads


def resolve_whisper_timeout(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float:
    return resolve_asr_settings(settings).timeout_seconds


def quality_flags(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> list[str]:
    flags: list[str] = []
    if settings.get("WHISPER_NO_GPU", "").lower() in {"1", "true", "yes"}:
        flags.append("--no-gpu")
    beam_size = settings.get("WHISPER_BEAM_SIZE")
    if beam_size:
        flags.extend(["-bs", str(max(1, int(beam_size)))])
    resolved = resolve_asr_settings(settings)
    if resolved.flash_attention:
        flags.append("-fa")
    vad_model = resolved.vad_model
    if vad_model is None and sys.platform == "darwin":
        model_path = resolved.model
        default_vad = model_path.expanduser().parent / "ggml-silero-v6.2.0.bin"
        if default_vad.is_file():
            vad_model = str(default_vad)
    if vad_model:
        vad_path = Path(vad_model).expanduser()
        if not vad_path.is_file():
            raise LocalTranscriptionError(f"VAD model not found: {vad_path}")
        flags.extend(["--vad", "-vm", str(vad_path)])
    return flags


def prepare_whisper_wav(
    input_path: Path, output_path: Path, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> Path:
    tools = find_ffmpeg_tools(settings.get("FFMPEG_PATH"))
    ffmpeg_path = tools[0] if tools else Path("ffmpeg")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(ffmpeg_path),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    subprocess.run(command, check=True)
    return output_path


def _segment_text(segment: dict) -> str:
    text = str(segment.get("text", "")).strip()
    return text


def parse_whisper_json(json_path: Path) -> WhisperResult:
    if not json_path.is_file():
        raise LocalTranscriptionError(f"Whisper JSON output not found: {json_path}")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise LocalTranscriptionError(f"Unexpected whisper JSON payload in {json_path}")

    segments = data.get("transcription") or data.get("segments") or []
    if not isinstance(segments, list):
        segments = []

    text_parts = [_segment_text(segment) for segment in segments if isinstance(segment, dict)]
    text = " ".join(part for part in text_parts if part).strip()
    if not text:
        text = str(data.get("text", "")).strip()

    language = data.get("language")
    if not language:
        result_section = data.get("result")
        if isinstance(result_section, dict):
            language = result_section.get("language")
    if isinstance(language, str):
        language = language.strip() or None
    else:
        language = None

    return WhisperResult(text=text, language=language, json_path=json_path)


def run_whisper_cli(
    wav_path: Path,
    output_prefix: Path,
    *,
    lang_code: str | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> WhisperResult:
    cli_path = resolve_whisper_cli(settings=settings)
    model_path = resolve_whisper_model(settings=settings)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    command = [
        str(cli_path),
        "-m",
        str(model_path),
        "-f",
        str(wav_path),
        "-t",
        str(resolve_whisper_threads(settings=settings)),
        "-oj",
        "-otxt",
        "-of",
        str(output_prefix),
    ]
    command.extend(quality_flags(settings=settings))
    if lang_code:
        command.extend(["-l", lang_code])

    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=resolve_whisper_timeout(settings=settings),
        )
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        stdout = (exc.stdout or "").strip()
        details = stderr or stdout or str(exc)
        raise LocalTranscriptionError(f"whisper-cli failed: {details}") from exc
    except subprocess.TimeoutExpired as exc:
        raise LocalTranscriptionError(f"whisper-cli timed out after {exc.timeout}s") from exc

    json_path = output_prefix.with_suffix(".json")
    if not json_path.is_file():
        json_path = Path(f"{output_prefix}.json")
    return parse_whisper_json(json_path)


def transcribe_audio_local(
    audio_path: Path,
    output_dir: Path,
    *,
    lang_code: str | None = None,
    output_stem: str | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> WhisperResult:
    wav_dir = output_dir / "whisper_wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    stem = output_stem or audio_path.stem
    wav_path = wav_dir / f"{stem}.16k.wav"
    if not wav_path.exists():
        prepare_whisper_wav(audio_path, wav_path, settings=settings)

    out_dir = output_dir / "whisper_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    output_prefix = out_dir / stem
    return run_whisper_cli(wav_path, output_prefix, lang_code=lang_code, settings=settings)


def transcribe_chunk_local(
    chunk_path: Path, lang_code: str, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> dict:
    out_dir = chunk_path.parent / "whisper_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    output_prefix = out_dir / chunk_path.stem

    if chunk_path.suffix.lower() == ".wav":
        result = run_whisper_cli(chunk_path, output_prefix, lang_code=lang_code, settings=settings)
    else:
        result = transcribe_audio_local(
            chunk_path,
            chunk_path.parent,
            lang_code=lang_code,
            output_stem=chunk_path.stem,
            settings=settings,
        )
    return {
        "text": result.text,
        "language": result.language,
        "local_asr_engine": "whisper_cpp",
        "asr_model": str(resolve_whisper_model(settings=settings)),
        "whisper_json": str(result.json_path),
    }


def detect_language_local(
    sample_path: Path, output_dir: Path, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> tuple[str | None, str]:
    result = transcribe_audio_local(
        sample_path,
        output_dir / "language_whisper",
        lang_code="auto",
        output_stem=f"{sample_path.stem}_lang",
        settings=settings,
    )
    from audioanalysis.core.detected_language import normalize_detected_language

    detected = normalize_detected_language(result.language)
    return detected, result.text

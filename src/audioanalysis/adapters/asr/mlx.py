"""
Local transcription via mlx-whisper on Apple Silicon.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


class MlxTranscriptionError(RuntimeError):
    """Raised when mlx-whisper is unavailable or returns invalid output."""


DEFAULT_MLX_WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"


def resolve_mlx_whisper_model(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str:
    return settings.get("MLX_WHISPER_MODEL", DEFAULT_MLX_WHISPER_MODEL).strip()


def mlx_language(lang_code: str | None) -> str | None:
    if not lang_code or lang_code == "auto":
        return None
    return lang_code


def _segment_text(segment: dict[str, Any]) -> str:
    return str(segment.get("text", "")).strip()


def _result_text(result: dict[str, Any]) -> str:
    text = str(result.get("text", "")).strip()
    if text:
        return text

    segments = result.get("segments")
    if not isinstance(segments, list):
        return ""
    return " ".join(
        _segment_text(segment) for segment in segments if isinstance(segment, dict)
    ).strip()


def _result_language(result: dict[str, Any]) -> str | None:
    language = result.get("language")
    if isinstance(language, str):
        return language.strip() or None
    return None


def _mlx_resume_enabled(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> bool:
    raw = settings.get("MLX_WHISPER_RESUME", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def load_cached_mlx_whisper_result(
    output_path: Path, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> dict[str, Any] | None:
    """Return a prior mlx-whisper chunk result when segments JSON already exists."""
    if not _mlx_resume_enabled(settings=settings) or not output_path.is_file():
        return None
    try:
        payload = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    text = _result_text(payload)
    if not text:
        return None
    model = resolve_mlx_whisper_model(settings=settings)
    return {
        "text": text,
        "language": _result_language(payload),
        "local_asr_engine": "mlx_whisper",
        "asr_model": model,
        "segments_path": str(output_path),
    }


def write_segments_json(result: dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def run_mlx_whisper(
    audio_path: Path,
    output_path: Path,
    *,
    lang_code: str | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> dict:
    try:
        import mlx_whisper
    except ImportError as exc:
        raise MlxTranscriptionError(
            "mlx-whisper is not installed. Run "
            "scripts/mac/setup_mlx_whisper_macos.sh on Apple Silicon."
        ) from exc

    model = resolve_mlx_whisper_model(settings=settings)
    kwargs: dict[str, Any] = {
        "path_or_hf_repo": model,
        "word_timestamps": settings.get("MLX_WHISPER_WORD_TIMESTAMPS", "0").lower()
        in {"1", "true", "yes"},
    }
    language = mlx_language(lang_code)
    if language:
        kwargs["language"] = language

    try:
        result = mlx_whisper.transcribe(str(audio_path), **kwargs)
    except Exception as exc:  # noqa: BLE001
        raise MlxTranscriptionError(f"mlx-whisper failed: {exc}") from exc

    if not isinstance(result, dict):
        raise MlxTranscriptionError("mlx-whisper returned an unexpected result payload.")

    text = _result_text(result)
    if not text:
        raise MlxTranscriptionError("mlx-whisper returned empty transcription text.")

    segments_path = write_segments_json(result, output_path)
    return {
        "text": text,
        "language": _result_language(result),
        "local_asr_engine": "mlx_whisper",
        "asr_model": model,
        "segments_path": str(segments_path),
    }


def transcribe_chunk_mlx(
    chunk_path: Path,
    lang_code: str,
    *,
    output_dir: Path | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> dict:
    out_dir = (output_dir or chunk_path.parent) / "mlx_whisper_out"
    output_path = out_dir / f"{chunk_path.stem}.json"
    cached = load_cached_mlx_whisper_result(output_path, settings=settings)
    if cached is not None:
        print(f"Reusing cached mlx-whisper chunk: {output_path.name}", flush=True)
        return cached
    return run_mlx_whisper(chunk_path, output_path, lang_code=lang_code, settings=settings)


def detect_language_mlx(
    sample_path: Path, output_dir: Path, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> tuple[str | None, str]:
    output_path = output_dir / "language_mlx_whisper" / f"{sample_path.stem}_lang.json"
    result = run_mlx_whisper(sample_path, output_path, lang_code="auto", settings=settings)

    from audioanalysis.core.detected_language import normalize_detected_language

    detected = normalize_detected_language(result.get("language"))
    return detected, str(result.get("text", ""))

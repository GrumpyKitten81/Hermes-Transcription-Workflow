"""Ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Optional

from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def configure_ffmpeg(custom_path: Optional[str] = None) -> Optional[Path]:
    """
    Resolve ffmpeg and ffprobe and prepend their directory to PATH.

    The function searches for ffmpeg in the following order:
    1. Supplied custom path (or FFMPEG_PATH env value passed through)
    2. User-requested default: C:\\Local\\_Tools\\ffmpeg-2024-09-26-git-f43916e217-full_build
    3. Bundled ffmpeg directory next to the repository (if present)
    4. Existing PATH
    """
    tools = find_ffmpeg_tools(custom_path)
    if not tools:
        return None

    ffmpeg_exe, _ = tools
    ffmpeg_dir = ffmpeg_exe.parent
    return ffmpeg_dir


def find_ffmpeg_tools(custom_path: Optional[str] = None) -> tuple[Path, Path] | None:
    """Return ffmpeg and ffprobe executable paths if both can be found."""
    candidates: Iterable[Path] = (
        Path(custom_path) if custom_path else None,
        *([DEFAULT_EXTERNAL_FFMPEG, BUNDLED_FFMPEG] if sys.platform == "win32" else []),
    )

    for base in candidates:
        if not base:
            continue

        for candidate in (base, base / "bin"):
            # Check for generic binary name (Linux/macOS) or .exe (Windows)
            ffmpeg_exe = candidate / "ffmpeg.exe"
            if not ffmpeg_exe.exists():
                ffmpeg_exe = candidate / "ffmpeg"

            ffprobe_exe = candidate / "ffprobe.exe"
            if not ffprobe_exe.exists():
                ffprobe_exe = candidate / "ffprobe"

            if ffmpeg_exe.exists() and ffprobe_exe.exists():
                return ffmpeg_exe, ffprobe_exe

    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    if ffmpeg_path and ffprobe_path:
        return Path(ffmpeg_path), Path(ffprobe_path)

    return None


def parse_time_to_seconds(time_str: str) -> float:
    """Parse time string to seconds. Accepts HH:MM:SS, MM:SS, or seconds."""
    parts = time_str.strip().split(":")
    try:
        if len(parts) == 1:
            return float(parts[0])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        raise ValueError
    except ValueError as exc:
        raise ValueError(
            f"Invalid time format '{time_str}'. Use HH:MM:SS, MM:SS, or seconds."
        ) from exc


def validate_time_parameters(
    start_time: Optional[float], end_time: Optional[float], audio_duration: float
) -> None:
    """Validate start and end time parameters against audio duration."""
    if start_time is not None and start_time < 0:
        raise ValueError("Start time cannot be negative")

    if end_time is not None and end_time < 0:
        raise ValueError("End time cannot be negative")

    if start_time is not None and start_time >= audio_duration:
        raise ValueError(
            f"Start time ({start_time}s) is beyond audio duration ({audio_duration:.2f}s)"
        )

    if end_time is not None and end_time > audio_duration:
        raise ValueError(f"End time ({end_time}s) is beyond audio duration ({audio_duration:.2f}s)")

    if start_time is not None and end_time is not None:
        if start_time >= end_time:
            raise ValueError(f"Start time ({start_time}s) must be before end time ({end_time}s)")
        if (end_time - start_time) < 1:
            raise ValueError(
                f"Time window too small: {end_time - start_time:.2f}s (minimum 1 second)"
            )


def probe_audio_duration_seconds(
    audio_path: Path,
    ffprobe_path: Path | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> float:
    """Return audio duration in seconds using ffprobe."""
    tools = find_ffmpeg_tools(settings.get("FFMPEG_PATH"))
    resolved_ffprobe = ffprobe_path or (tools[1] if tools else Path("ffprobe"))
    result = subprocess.run(
        [
            str(resolved_ffprobe),
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise ValueError(f"Could not parse audio duration from ffprobe: {result.stdout!r}") from exc
    if duration <= 0:
        raise ValueError(f"Audio duration must be positive: {duration}")
    return duration


def run_ffmpeg_extract(
    input_path: Path,
    output_path: Path,
    start_time: float | None = None,
    duration: float | None = None,
    bitrate: str = "128k",
    audio_filter: str | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> None:
    """Extract an MP3 segment using ffmpeg."""
    tools = find_ffmpeg_tools(settings.get("FFMPEG_PATH"))
    ffmpeg_path = tools[0] if tools else Path("ffmpeg")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [str(ffmpeg_path), "-hide_banner", "-loglevel", "error", "-y"]
    if start_time is not None:
        command.extend(["-ss", f"{start_time:.3f}"])
    if duration is not None:
        command.extend(["-t", f"{duration:.3f}"])
    command.extend(["-i", str(input_path), "-vn"])
    if audio_filter:
        command.extend(["-af", audio_filter])
    command.extend(["-acodec", "libmp3lame", "-b:a", bitrate, str(output_path)])
    subprocess.run(command, check=True)


def run_ffmpeg_extract_wav(
    input_path: Path,
    output_path: Path,
    start_time: float | None = None,
    duration: float | None = None,
    audio_filter: str | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> None:
    """Extract a 16 kHz mono WAV segment for whisper.cpp."""
    tools = find_ffmpeg_tools(settings.get("FFMPEG_PATH"))
    ffmpeg_path = tools[0] if tools else Path("ffmpeg")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [str(ffmpeg_path), "-hide_banner", "-loglevel", "error", "-y"]
    if start_time is not None:
        command.extend(["-ss", f"{start_time:.3f}"])
    if duration is not None:
        command.extend(["-t", f"{duration:.3f}"])
    command.extend(["-i", str(input_path), "-vn"])
    if audio_filter:
        command.extend(["-af", audio_filter])
    command.extend(["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(output_path)])
    subprocess.run(command, check=True)


DEFAULT_EXTERNAL_FFMPEG = Path(r"C:\Local\_Tools\ffmpeg-2024-09-26-git-f43916e217-full_build")
BUNDLED_FFMPEG = Path(__file__).resolve().parents[2] / "ffmpeg-2024-09-26-git-f43916e217-full_build"

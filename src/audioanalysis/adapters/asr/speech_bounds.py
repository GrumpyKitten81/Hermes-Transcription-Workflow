"""Detect effective speech bounds in long recordings with trailing silence."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.infrastructure.ffmpeg import find_ffmpeg_tools, probe_audio_duration_seconds

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")


def trailing_silence_trim_enabled(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> bool:
    configured = settings.get("TRIM_TRAILING_SILENCE", "true").strip().lower()
    return configured not in {"0", "false", "no"}


def trailing_silence_noise_db(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float:
    configured = settings.get("TRAILING_SILENCE_NOISE_DB", "-40").strip()
    return float(configured)


def trailing_silence_min_duration(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float:
    configured = settings.get("TRAILING_SILENCE_MIN_DURATION", "2").strip()
    return max(0.5, float(configured))


def trailing_silence_padding_seconds(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float:
    configured = settings.get("TRAILING_SILENCE_PADDING_SECONDS", "1.5").strip()
    return max(0.0, float(configured))


def trailing_silence_min_speech_seconds(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float:
    configured = settings.get("TRAILING_SILENCE_MIN_SPEECH_SECONDS", "60").strip()
    return max(1.0, float(configured))


def parse_silencedetect_events(stderr: str) -> list[tuple[str, float]]:
    events: list[tuple[str, float]] = []
    for line in stderr.splitlines():
        start_match = _SILENCE_START_RE.search(line)
        if start_match:
            events.append(("start", float(start_match.group(1))))
            continue
        end_match = _SILENCE_END_RE.search(line)
        if end_match:
            events.append(("end", float(end_match.group(1))))
    return events


def effective_audio_end_from_silence_events(
    events: list[tuple[str, float]],
    *,
    duration_seconds: float,
    min_speech_seconds: float,
    padding_seconds: float,
) -> float | None:
    if not events or duration_seconds <= 0:
        return None

    trailing_silence_start: float | None = None
    for index, (event_type, timestamp) in enumerate(events):
        if event_type != "start":
            continue
        following_end = None
        for next_type, next_timestamp in events[index + 1 :]:
            if next_type == "end":
                following_end = next_timestamp
                break
        if following_end is None:
            trailing_silence_start = timestamp
            break
        if duration_seconds - following_end <= 0.75:
            trailing_silence_start = timestamp
            break

    if trailing_silence_start is None:
        return None
    if trailing_silence_start < min_speech_seconds:
        return None

    effective_end = min(duration_seconds, trailing_silence_start + padding_seconds)
    if effective_end >= duration_seconds - 1.0:
        effective_end = trailing_silence_start + padding_seconds
    if effective_end <= min_speech_seconds:
        return None
    return effective_end


def detect_effective_audio_end(
    audio_path: Path, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> float | None:
    """Return an ffmpeg-derived end time that drops long trailing silence."""
    tools = find_ffmpeg_tools(settings.get("FFMPEG_PATH"))
    if tools is None:
        return None
    ffmpeg_exe, _ = tools

    duration_seconds = probe_audio_duration_seconds(audio_path, settings=settings)
    noise_db = trailing_silence_noise_db(settings=settings)
    min_duration = trailing_silence_min_duration(settings=settings)
    filter_expr = f"silencedetect=noise={noise_db}dB:d={min_duration}"

    result = subprocess.run(
        [
            str(ffmpeg_exe),
            "-hide_banner",
            "-nostats",
            "-i",
            str(audio_path),
            "-af",
            filter_expr,
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    events = parse_silencedetect_events(result.stderr)
    return effective_audio_end_from_silence_events(
        events,
        duration_seconds=duration_seconds,
        min_speech_seconds=trailing_silence_min_speech_seconds(settings=settings),
        padding_seconds=trailing_silence_padding_seconds(settings=settings),
    )

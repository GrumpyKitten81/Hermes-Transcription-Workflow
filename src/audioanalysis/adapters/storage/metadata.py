"""Metadata."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from audioanalysis.core.recording import RecordingTimestamp, _parse_datetime_candidate


def parse_recording_timestamp(
    audio_path: Path,
    *,
    name_hint: str | None = None,
) -> RecordingTimestamp:
    """Parse recording timestamp from audio filename, parent folder, or optional hint."""
    candidates: list[str] = [audio_path.stem, audio_path.parent.name]
    if name_hint:
        candidates.append(name_hint)
    for candidate in candidates:
        parsed = _parse_datetime_candidate(candidate)
        if parsed is not None:
            return RecordingTimestamp(recording_datetime=parsed, time_from_name=True)
    return RecordingTimestamp(
        recording_datetime=datetime.fromtimestamp(audio_path.stat().st_mtime),
        time_from_name=False,
    )


def parse_recording_datetime(audio_path: Path) -> datetime:
    """Parse recording timestamp from audio filename or parent folder."""
    return parse_recording_timestamp(audio_path).recording_datetime

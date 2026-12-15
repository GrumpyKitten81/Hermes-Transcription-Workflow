"""Identity."""

from __future__ import annotations

from pathlib import Path

from audioanalysis.adapters.storage.metadata import parse_recording_timestamp
from audioanalysis.core.recording import (
    format_transcript_id,
    parse_transcript_json_timestamp,
)

TRANSCRIPT_ID_GLOB = "TID-*.txt"


def write_transcript_id_file(run_dir: Path, transcript_id: str) -> Path:
    """Write ``TID-YYYYMMDD-HHMM.txt`` into a run directory."""
    path = run_dir / f"{transcript_id}.txt"
    path.write_text(transcript_id + "\n", encoding="utf-8")
    return path


def create_transcript_id(
    audio_path: Path,
    transcript_timestamp: str,
    *,
    run_dir: Path,
    name_hint: str | None = None,
) -> tuple[str, Path]:
    """Derive and persist a transcript ID for one run."""
    recording = parse_recording_timestamp(audio_path, name_hint=name_hint)
    transcript_datetime = parse_transcript_json_timestamp(transcript_timestamp)
    transcript_id = format_transcript_id(recording, transcript_datetime)
    path = write_transcript_id_file(run_dir, transcript_id)
    return transcript_id, path

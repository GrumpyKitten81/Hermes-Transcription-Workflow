"""Recording."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime

MAX_SLUG_LENGTH = 40


@dataclass(frozen=True)
class RecordingTimestamp:
    """Recording date/time with metadata about how it was derived."""

    recording_datetime: datetime
    time_from_name: bool


def _parse_datetime_candidate(candidate: str) -> datetime | None:
    match = RECORDING_DATETIME_RE.match(candidate)
    if not match:
        return None
    return datetime.strptime(
        f"{match.group('date')}{match.group('time')}",
        "%Y%m%d%H%M%S",
    )


def parse_transcript_json_timestamp(timestamp: str) -> datetime:
    """Parse the ``timestamp`` field written by ``save_transcription``."""
    return datetime.strptime(timestamp, "%Y%m%d_%H%M%S")


def format_transcript_id(
    recording: RecordingTimestamp,
    transcript_datetime: datetime,
) -> str:
    """Build a transcript ID like ``TID-YYYYMMDD-HHMM``."""
    date_part = recording.recording_datetime.strftime("%Y%m%d")
    if recording.time_from_name:
        time_part = recording.recording_datetime.strftime("%H%M")
    else:
        time_part = transcript_datetime.strftime("%H%M")
    return f"TID-{date_part}-{time_part}"


def slugify_label(text: str, *, max_length: int = MAX_SLUG_LENGTH) -> str:
    """Convert free text to a filesystem-safe kebab-case slug."""
    normalized = unicodedata.normalize("NFKD", text.strip().lower())
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    if not slug:
        return DEFAULT_PURPOSE_LABEL
    if len(slug) <= max_length:
        return slug
    trimmed = slug[:max_length].rstrip("-")
    return trimmed or DEFAULT_PURPOSE_LABEL


RECORDING_DATETIME_RE = re.compile(r"^(?P<date>\d{8})_(?P<time>\d{6})")
DEFAULT_PURPOSE_LABEL = "gespraech"

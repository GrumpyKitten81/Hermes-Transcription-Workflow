"""Transcript."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class TranscriptQualityError(RuntimeError):
    """Raised when transcript quality is too poor for further processing."""


class TranscriptRejectedError(TranscriptQualityError):
    """Raised when a recording is intentionally skipped (too short, no usable speech)."""


@dataclass(frozen=True)
class TranscriptContext:
    id: str
    label: str
    classification_hint: str
    correction_prompt: str = ""
    terms: tuple[str, ...] = ()
    term_corrections: tuple[dict[str, str], ...] = ()
    is_failure: bool = False


@dataclass(frozen=True)
class ContextClassification:
    context_id: str
    label: str
    is_failure: bool


@dataclass(frozen=True)
class PreprocessedTranscript:
    original_text: str
    cleaned_text: str
    cleaned_path: Path
    context_id: str
    context_label: str

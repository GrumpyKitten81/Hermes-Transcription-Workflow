"""Detected language."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from audioanalysis.core.language import normalize_language
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

LANGUAGE_ALIASES = {
    "de": "DE",
    "deu": "DE",
    "ger": "DE",
    "german": "DE",
    "deutsch": "DE",
    "en": "EN",
    "eng": "EN",
    "english": "EN",
    "englisch": "EN",
    "es": "ES",
    "spa": "ES",
    "spanish": "ES",
    "spanisch": "ES",
    "espanol": "ES",
}


class LanguageDetectionError(RuntimeError):
    """Raised when an audio file cannot be classified as DE, EN, or ES."""


@dataclass(frozen=True)
class LanguageDetection:
    language: str
    iso_code: str
    confidence: float
    sample_transcript: str
    source: str


def normalize_detected_language(value: str | None) -> str | None:
    if not value:
        return None

    ascii_value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^A-Za-z]", "", ascii_value).lower()
    if not cleaned:
        return None

    detected = LANGUAGE_ALIASES.get(cleaned)
    if detected:
        return detected

    upper = cleaned.upper()
    try:
        normalize_language(upper)
    except ValueError:
        return None
    return upper


def resolve_fallback_language(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str:
    if settings.get("LANGUAGE_FALLBACK_ENABLED", "true").lower() in {"0", "false", "no"}:
        raise LanguageDetectionError("Language fallback is disabled and detection failed.")
    fallback = settings.get("LANGUAGE_FALLBACK", "DE").strip().upper()
    try:
        normalize_language(fallback)
    except ValueError as exc:
        raise LanguageDetectionError(f"Unsupported LANGUAGE_FALLBACK value: {fallback}") from exc
    return fallback

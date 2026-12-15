"""Language."""

from __future__ import annotations


def normalize_language(language: str) -> tuple[str, str]:
    """Return the project language code and ISO-639-1 code for supported languages."""
    normalized = language.strip().upper()
    lang_code = SUPPORTED_LANGUAGES.get(normalized)
    if not lang_code:
        supported = ", ".join(sorted(SUPPORTED_LANGUAGES))
        raise ValueError(f"Unsupported language: {language}. Use one of: {supported}.")
    return normalized, lang_code


SUPPORTED_LANGUAGES = {"EN": "en", "DE": "de", "ES": "es", "AUTO": "auto"}

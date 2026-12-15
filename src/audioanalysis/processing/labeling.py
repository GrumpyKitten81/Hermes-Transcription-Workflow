"""Derive recording date and a short purpose label for output folder names."""

from __future__ import annotations

import re
from pathlib import Path

from audioanalysis.core.ports import DEFAULT_SERVICES, ModelRouter, Services
from audioanalysis.core.recording import (
    slugify_label,
)
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

RECORDING_DATETIME_RE = re.compile(r"^(?P<date>\d{8})_(?P<time>\d{6})")
OPENING_HEURISTIC_CHARS = 1200
DEFAULT_LABEL_SAMPLE_MINUTES = 3
DEFAULT_LABEL_CHARS_PER_MINUTE = 1000
DEFAULT_LABEL_MAX_TOKENS = 1024
DEFAULT_PURPOSE_LABEL = "gespraech"

MEETING_WITH_RE = re.compile(
    r"(?i)\b(?:meeting|meetings|call|gespräch|gespraech|telefonat)\s+mit\s+"
    r"([A-Za-zÀ-ÿ][\wÀ-ÿ\s\-]{2,40})"
)
MEETING_TOPIC_RE = re.compile(
    r"(?i)\bmeeting\s+(?:zur?m?|über|zu)\s+([A-Za-zÀ-ÿ][\wÀ-ÿ\s\-]{2,40})"
)
JOUR_FIX_RE = re.compile(
    r"(?i)\b(?:jour\s*fix|jofix|geofix|opus\s+jofix|opus\s+geofix|daily|standup|stand-up|retro)\b"
)

LABEL_LLM_SYSTEM_PROMPT = (
    "Du vergibst kurze Schlagwörter für Sprachaufnahmen. "
    "Antworte ausschließlich mit genau einer Zeile: 2–4 deutsche Wörter in kebab-case "
    "(Bindestriche, Kleinbuchstaben). Kein Englisch, kein JSON, keine Erklärung, "
    "keine Anführungszeichen, kein Reasoning."
)

PURE_KEBAB_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+){0,4}$")
BACKTICK_SLUG_RE = re.compile(r"`([a-z0-9]+(?:-[a-z0-9]+){0,4})`")
BLOCKED_LABEL_SLUGS = frozenset(
    {
        "no",
        "yes",
        "ja",
        "nein",
        "ok",
        "gespraech",
        "gesprach",
        "meeting",
        "call",
        "test",
    }
)


def label_sample_chars(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    configured_chars = settings.get("RECORDING_LABEL_SAMPLE_CHARS", "").strip()
    if configured_chars:
        return max(100, int(configured_chars))
    minutes = float(
        settings.get("RECORDING_LABEL_SAMPLE_MINUTES", str(DEFAULT_LABEL_SAMPLE_MINUTES))
    )
    chars_per_minute = int(
        settings.get("RECORDING_LABEL_CHARS_PER_MINUTE", str(DEFAULT_LABEL_CHARS_PER_MINUTE))
    )
    return max(500, int(minutes * chars_per_minute))


def label_max_tokens(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    configured = settings.get("RECORDING_LABEL_MAX_TOKENS", "").strip()
    if configured:
        return max(64, int(configured))
    return DEFAULT_LABEL_MAX_TOKENS


def opening_excerpt(transcript: str, *, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str:
    """Return only the opening portion of a transcript (default: first few minutes)."""
    sample_chars = label_sample_chars(settings=settings)
    source = transcript.strip()
    if not source:
        return ""
    if len(source) <= sample_chars:
        return source

    trimmed = source[:sample_chars]
    window_start = int(sample_chars * 0.8)
    split_at = max(
        trimmed.rfind(". ", window_start),
        trimmed.rfind("! ", window_start),
        trimmed.rfind("? ", window_start),
    )
    if split_at >= window_start:
        return trimmed[: split_at + 1].strip()
    return trimmed.strip()


def extract_opening_label(
    transcript: str, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> str | None:
    """Try to read an explicit purpose from the opening lines of a transcript."""
    excerpt = opening_excerpt(transcript, settings=settings)[:OPENING_HEURISTIC_CHARS]
    if not excerpt:
        return None

    meeting_match = MEETING_WITH_RE.search(excerpt)
    if meeting_match:
        subject = meeting_match.group(1).strip()
        subject = re.split(r"[.,;:\n]", subject, maxsplit=1)[0].strip()
        if subject:
            return slugify_label(f"meeting-mit-{subject}")

    topic_match = MEETING_TOPIC_RE.search(excerpt)
    if topic_match:
        subject = topic_match.group(1).strip()
        subject = re.split(r"[.,;:\n]", subject, maxsplit=1)[0].strip()
        if subject:
            return slugify_label(f"meeting-{subject}")

    if JOUR_FIX_RE.search(excerpt):
        return "jour-fix"

    return None


def is_usable_label_slug(slug: str) -> bool:
    if not slug or slug == DEFAULT_PURPOSE_LABEL:
        return False
    if slug in BLOCKED_LABEL_SLUGS:
        return False
    if len(slug) < 4:
        return False
    return bool(PURE_KEBAB_SLUG_RE.fullmatch(slug))


def extract_label_from_response(response: str) -> str:
    """Pick a slug from free-form LLM output, preferring explicit kebab-case lines."""
    stripped = response.strip()
    if is_usable_label_slug(stripped):
        return stripped

    backtick_candidates = [
        match.group(1)
        for match in BACKTICK_SLUG_RE.finditer(response.lower())
        if is_usable_label_slug(match.group(1))
    ]
    if backtick_candidates:
        return backtick_candidates[-1]

    line_candidates: list[str] = []
    for line in response.splitlines():
        cleaned = line.strip(" \"'`-*•")
        if is_usable_label_slug(cleaned):
            line_candidates.append(cleaned)

    if line_candidates:
        return line_candidates[-1]

    for line in reversed([line.strip(" \"'`") for line in response.splitlines() if line.strip()]):
        slug = slugify_label(line)
        if is_usable_label_slug(slug):
            return slug

    fallback = slugify_label(response)
    if is_usable_label_slug(fallback):
        return fallback
    return DEFAULT_PURPOSE_LABEL


def infer_label_llm(
    transcript: str,
    model_manager: ModelRouter | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> str:
    """Ask the local LLM for a short purpose slug when heuristics fail."""
    from audioanalysis.core.llm import LocalModelError

    model = model_manager.model_for_step("infer_label") if model_manager else None
    trimmed = opening_excerpt(transcript, settings=settings)
    if not trimmed:
        return DEFAULT_PURPOSE_LABEL

    user_prompt = (
        "Leite aus dem folgenden Transkriptausschnitt (Anfang des Gesprächs) "
        "ein kurzes Schlagwort ab, das den Zweck des Gesprächs beschreibt.\n\n"
        f"{trimmed}"
    )
    try:
        response = services.text.complete_text(
            LABEL_LLM_SYSTEM_PROMPT,
            user_prompt,
            model=model,
            operation="infer_recording_label",
            reasoning_effort=None,
            extra={
                "excerpt_chars": len(trimmed),
                "label_sample_chars": label_sample_chars(settings=settings),
            },
            max_tokens=label_max_tokens(settings=settings),
            fail_on_length_truncation=False,
            settings=settings,
            diagnostics=services.diagnostics,
        )
    except (LocalModelError, RuntimeError):
        return DEFAULT_PURPOSE_LABEL

    slug = extract_label_from_response(response)
    if is_usable_label_slug(slug):
        return slug
    return DEFAULT_PURPOSE_LABEL


def resolve_recording_label(
    transcript: str,
    audio_path: Path,
    *,
    model_manager: ModelRouter | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> str:
    """Resolve a short folder slug: opening heuristic, then LLM, then fallback."""
    opening = extract_opening_label(transcript, settings=settings)
    if opening:
        return opening
    return infer_label_llm(
        transcript, model_manager=model_manager, settings=settings, services=services
    )

"""Heuristics for detecting and cleaning low-quality ASR output."""

from __future__ import annotations

import re

from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)

# Thirty words are long enough to be a substantive passage while avoiding false
# positives from ordinary conversational phrases.
DEFAULT_REPEATED_BLOCK_MIN_WORDS = 30


def _normalize_fragment(fragment: str) -> str:
    return _WHITESPACE_RE.sub(" ", fragment.strip().lower())


def _repeated_block_signatures(text: str, *, min_words: int) -> set[tuple[str, ...]]:
    """Return normalized, non-overlapping repeated word windows in *text*."""
    words = _WORD_RE.findall(text.lower())
    if len(words) < min_words * 2:
        return set()

    first_occurrence: dict[tuple[str, ...], int] = {}
    repeated: set[tuple[str, ...]] = set()
    for start in range(len(words) - min_words + 1):
        block = tuple(words[start : start + min_words])
        previous_start = first_occurrence.get(block)
        if previous_start is None:
            first_occurrence[block] = start
        elif start - previous_start >= min_words:
            repeated.add(block)
    return repeated


def _extend_matching_word_run(word_texts: list[str], start_a: int, start_b: int) -> int:
    length = 0
    limit = min(len(word_texts) - start_a, len(word_texts) - start_b)
    while length < limit:
        if word_texts[start_a + length].lower() != word_texts[start_b + length].lower():
            break
        length += 1
    return length


def _merge_char_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        previous_start, previous_end = merged[-1]
        if start <= previous_end:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


def _find_later_duplicate_spans(
    text: str,
    *,
    min_words: int,
    block_filter: set[tuple[str, ...]] | None = None,
) -> list[tuple[int, int]]:
    """Return char spans for duplicate passages, keeping the first occurrence."""
    matches = list(_WORD_RE.finditer(text))
    if len(matches) < min_words * 2:
        return []

    word_texts = [match.group(0) for match in matches]
    first_occurrence: dict[tuple[str, ...], int] = {}
    spans: list[tuple[int, int]] = []

    start = 0
    while start <= len(word_texts) - min_words:
        block = tuple(word.lower() for word in word_texts[start : start + min_words])
        previous_start = first_occurrence.get(block)
        if previous_start is None:
            first_occurrence[block] = start
            start += 1
            continue
        if start - previous_start < min_words:
            start += 1
            continue
        if block_filter is not None and block not in block_filter:
            start += 1
            continue

        match_len = _extend_matching_word_run(word_texts, previous_start, start)
        if match_len < min_words:
            start += 1
            continue

        char_start = matches[start].start()
        char_end = matches[start + match_len - 1].end()
        spans.append((char_start, char_end))
        start += match_len

    return _merge_char_spans(spans)


def _remove_char_spans(text: str, spans: list[tuple[int, int]]) -> str:
    if not spans:
        return text.strip()

    result = text
    for start, end in reversed(spans):
        before = result[:start].rstrip()
        after = result[end:].lstrip()
        if before and after:
            result = f"{before} {after}".strip()
        else:
            result = (before or after).strip()
    return result.strip()


def remove_later_duplicate_passages(
    text: str,
    *,
    min_words: int = DEFAULT_REPEATED_BLOCK_MIN_WORDS,
) -> str:
    """Remove later occurrences of repeated word passages from ASR or transcript text."""
    cleaned = text
    for _ in range(3):
        spans = _find_later_duplicate_spans(cleaned, min_words=min_words)
        if not spans:
            break
        next_cleaned = _remove_char_spans(cleaned, spans)
        if next_cleaned == cleaned:
            break
        cleaned = next_cleaned
    return cleaned


def remove_unexpected_repeated_passages(
    source: str,
    candidate: str,
    *,
    min_words: int = DEFAULT_REPEATED_BLOCK_MIN_WORDS,
) -> str:
    """Strip repeated LLM output passages that were not already repeated in the source."""
    candidate_blocks = _repeated_block_signatures(candidate, min_words=min_words)
    if not candidate_blocks:
        return candidate
    source_blocks = _repeated_block_signatures(source, min_words=min_words)
    unexpected = candidate_blocks - source_blocks
    if not unexpected:
        return candidate

    spans = _find_later_duplicate_spans(
        candidate,
        min_words=min_words,
        block_filter=unexpected,
    )
    return _remove_char_spans(candidate, spans)


def has_unexpected_repeated_text_block(
    source: str,
    candidate: str,
    *,
    min_words: int = DEFAULT_REPEATED_BLOCK_MIN_WORDS,
) -> bool:
    """Detect a long repeated LLM output passage absent from the source text.

    Repetitions already present in the source are tolerated. This intentionally
    does not modify the candidate: a generated duplicate should be retried or
    rejected, not silently deleted from a delivery transcript.
    """
    candidate_blocks = _repeated_block_signatures(candidate, min_words=min_words)
    if not candidate_blocks:
        return False
    source_blocks = _repeated_block_signatures(source, min_words=min_words)
    return bool(candidate_blocks - source_blocks)


def dedupe_consecutive_sentences(text: str) -> str:
    """Collapse runs of identical consecutive sentences."""
    parts = _SENTENCE_SPLIT_RE.split(text.strip())
    if not parts:
        return text.strip()

    deduped: list[str] = []
    previous_key = ""
    for part in parts:
        fragment = part.strip()
        if not fragment:
            continue
        key = _normalize_fragment(fragment)
        if key and key == previous_key:
            continue
        deduped.append(fragment)
        previous_key = key
    return " ".join(deduped).strip()


def _find_repetitive_run_start(text: str, *, min_unit: int, min_repeats: int) -> int | None:
    if len(text) < min_unit * min_repeats:
        return None

    max_unit = min(240, len(text) // min_repeats)
    for unit_len in range(max_unit, min_unit - 1, -1):
        limit = len(text) - unit_len * min_repeats
        for start in range(0, max(0, limit) + 1):
            unit = text[start : start + unit_len]
            if len(unit.strip()) < min_unit:
                continue
            repeats = 1
            pos = start + unit_len
            while text[pos : pos + unit_len] == unit:
                repeats += 1
                pos += unit_len
            if repeats >= min_repeats:
                return start
    return None


def _collapse_longest_run_at(
    text: str,
    start: int,
    *,
    min_unit: int,
    max_unit: int,
    min_repeats: int,
) -> tuple[str, bool]:
    for unit_len in range(min(max_unit, len(text) - start), min_unit - 1, -1):
        unit = text[start : start + unit_len]
        if len(unit.strip()) < min_unit:
            continue
        repeats = 1
        pos = start + unit_len
        while pos + unit_len <= len(text) and text[pos : pos + unit_len] == unit:
            repeats += 1
            pos += unit_len
        if repeats >= min_repeats:
            prefix = text[:start].rstrip()
            suffix = text[start + unit_len * repeats :].lstrip()
            collapsed = f"{prefix} {suffix}".strip()
            return collapsed, True
    return text, False


def remove_repetitive_runs(text: str, *, min_unit: int = 20, min_repeats: int = 4) -> str:
    """Remove long immediately repeated phrase loops from ASR output."""
    cleaned = text
    for threshold in (min_repeats, 2):
        if threshold > min_repeats:
            continue
        while True:
            changed = False
            index = 0
            while index <= len(cleaned) - min_unit * threshold:
                cleaned, found = _collapse_longest_run_at(
                    cleaned,
                    index,
                    min_unit=min_unit,
                    max_unit=120,
                    min_repeats=threshold,
                )
                if found:
                    changed = True
                    break
                index += 1
            if not changed:
                break
    return cleaned


_MEETING_END_MARKERS = (
    "bis später",
    "tschüss",
    "tschau",
    "ciao",
    "schönen tag",
    "schönes wochenende",
    "wir sind durch",
)


def trim_after_meeting_end(text: str, *, min_tail_chars: int = 40) -> str:
    """Drop long ASR hallucination tails that follow a clear meeting goodbye."""
    lowered = text.lower()
    best_cut = -1
    for marker in _MEETING_END_MARKERS:
        position = lowered.rfind(marker)
        if position < 0:
            continue
        end = position + len(marker)
        while end < len(text) and text[end] not in ".!?…":
            end += 1
        if end < len(text) and text[end] in ".!?…":
            end += 1
        tail = text[end:].strip()
        if (
            len(tail) >= min_tail_chars
            and _looks_like_low_information_tail(tail)
            and end > best_cut
        ):
            best_cut = end
    if best_cut > 0:
        return text[:best_cut].rstrip()
    return text


def _looks_like_low_information_tail(tail: str) -> bool:
    """Detect a short useful residue hidden inside a much larger repetition loop."""
    simplified = dedupe_consecutive_sentences(tail)
    simplified = remove_repetitive_runs(simplified)
    simplified = trim_repetitive_tail(simplified)
    simplified = dedupe_consecutive_sentences(simplified)
    words = _WORD_RE.findall(simplified)
    if len(words) > 60:
        return False
    return len(simplified) <= len(tail) * 0.35


def _trailing_repetitive_sentence_count(sentences: list[str], *, min_repeats: int) -> int:
    if not sentences:
        return 0

    last_key = _normalize_fragment(sentences[-1])
    if not last_key:
        return 0

    count = 0
    for sentence in reversed(sentences):
        if _normalize_fragment(sentence) != last_key:
            break
        count += 1
    return count if count >= min_repeats else 0


def trim_repetitive_tail(text: str, *, tail_window_chars: int = 4000, min_repeats: int = 5) -> str:
    """Drop a low-information repetitive suffix, keeping earlier speech."""
    sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(text.strip()) if part.strip()]
    if not sentences:
        return text

    trailing_count = _trailing_repetitive_sentence_count(sentences, min_repeats=min_repeats)
    if trailing_count:
        kept = sentences[: len(sentences) - trailing_count]
        if len(" ".join(kept)) >= 200:
            return " ".join(kept).strip()

    if len(text) <= tail_window_chars:
        return text

    tail = text[-tail_window_chars:]
    tail_start = _find_repetitive_run_start(tail, min_unit=12, min_repeats=min_repeats)
    if tail_start is None:
        return text

    absolute_start = len(text) - tail_window_chars + tail_start
    prefix = text[:absolute_start].rstrip()
    if len(prefix) < 200:
        return text
    return prefix


def sanitize_asr_transcript(text: str) -> str:
    """Best-effort cleanup of repetitive ASR hallucinations before LLM steps."""
    cleaned = text.strip()
    if not cleaned:
        return cleaned

    cleaned = trim_after_meeting_end(cleaned)
    cleaned = dedupe_consecutive_sentences(cleaned)
    cleaned = remove_repetitive_runs(cleaned)
    cleaned = trim_repetitive_tail(cleaned)
    cleaned = dedupe_consecutive_sentences(cleaned)
    cleaned = remove_later_duplicate_passages(cleaned)
    cleaned = trim_repetitive_tail(cleaned)
    return cleaned.strip()


def classification_sample(text: str, sample_chars: int) -> str:
    """Build a classification sample from cleaned transcript text."""
    cleaned = sanitize_asr_transcript(text)
    if not cleaned:
        return ""
    return cleaned[:sample_chars]


MIN_CORRECTION_TRANSCRIPT_CHARS = 80


def looks_like_failed_transcription(text: str) -> bool:
    """Return True when repetitive garbage dominates an otherwise empty transcript."""
    source = text.strip()
    cleaned = sanitize_asr_transcript(text)
    if not cleaned:
        return True

    head = cleaned[:4000]
    head_words = head.split()
    sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]
    if len(head_words) >= 8:
        head_unique_ratio = len({word.lower() for word in head_words}) / len(head_words)
        if head_unique_ratio >= 0.3 and len(sentences) >= 2:
            return False

    if len(cleaned) < MIN_CORRECTION_TRANSCRIPT_CHARS:
        return True

    if len(source) >= 200 and len(cleaned) < 150:
        if _find_repetitive_run_start(cleaned, min_unit=12, min_repeats=2) is not None:
            return True

    if len(source) >= 400 and len(cleaned) < len(source) * 0.08:
        return True

    if len(head_words) >= 30:
        head_unique_ratio = len({word.lower() for word in head_words}) / len(head_words)
        if head_unique_ratio >= 0.25:
            return False

    words = cleaned.split()
    if len(words) < 40:
        return False

    unique_ratio = len({word.lower() for word in words}) / len(words)
    if unique_ratio < 0.12:
        return True

    repetitive_start = _find_repetitive_run_start(head, min_unit=20, min_repeats=6)
    if repetitive_start is not None and repetitive_start < 100:
        return True
    return False


def transcript_sanitization_enabled(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> bool:
    configured = settings.get("TRANSCRIPT_SANITIZE_REPETITIONS", "true").strip().lower()
    return configured not in {"0", "false", "no"}


def transcript_structure_enabled(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> bool:
    configured = settings.get("TRANSCRIPT_STRUCTURE_ENABLED", "true").strip().lower()
    return configured not in {"0", "false", "no"}


def paragraph_max_sentences(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    configured = settings.get("TRANSCRIPT_PARAGRAPH_MAX_SENTENCES", "").strip()
    if not configured:
        return 4
    return max(1, int(configured))


def paragraph_max_chars(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    configured = settings.get("TRANSCRIPT_PARAGRAPH_MAX_CHARS", "").strip()
    if not configured:
        return 800
    return max(80, int(configured))


def split_sentences(text: str) -> list[str]:
    """Split text into sentence fragments, preserving non-empty parts."""
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text.strip()) if part.strip()]


def _bundle_sentences_into_paragraphs(
    sentences: list[str],
    *,
    max_sentences_per_paragraph: int,
    max_chars_per_paragraph: int,
) -> list[str]:
    if not sentences:
        return []

    paragraphs: list[str] = []
    current: list[str] = []

    def flush_current() -> None:
        nonlocal current
        if current:
            paragraphs.append(" ".join(current).strip())
            current = []

    for sentence in sentences:
        projected = " ".join([*current, sentence]).strip()
        over_sentence_limit = current and len(current) >= max_sentences_per_paragraph
        over_char_limit = current and len(projected) > max_chars_per_paragraph
        if over_sentence_limit or over_char_limit:
            flush_current()
        current.append(sentence)

    flush_current()

    if len(paragraphs) >= 2 and len(split_sentences(paragraphs[-1])) < 2:
        paragraphs[-2] = f"{paragraphs[-2]} {paragraphs[-1]}".strip()
        paragraphs.pop()

    return paragraphs


def structure_transcript_paragraphs(
    text: str,
    *,
    max_sentences_per_paragraph: int | None = None,
    max_chars_per_paragraph: int | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> str:
    """Format flowing transcript text into short paragraphs separated by blank lines."""
    source = text.strip()
    if not source:
        return source

    max_sentences = (
        max_sentences_per_paragraph
        if max_sentences_per_paragraph is not None
        else paragraph_max_sentences(settings=settings)
    )
    max_chars = (
        max_chars_per_paragraph
        if max_chars_per_paragraph is not None
        else paragraph_max_chars(settings=settings)
    )

    blocks = [block.strip() for block in re.split(r"\n\s*\n", source) if block.strip()]
    if not blocks:
        return source

    paragraphs: list[str] = []
    for block in blocks:
        block_sentences = split_sentences(block)
        if not block_sentences:
            continue
        paragraphs.extend(
            _bundle_sentences_into_paragraphs(
                block_sentences,
                max_sentences_per_paragraph=max_sentences,
                max_chars_per_paragraph=max_chars,
            )
        )

    return "\n\n".join(paragraphs).strip()


def apply_transcript_structure(text: str, *, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str:
    """Apply paragraph structuring when enabled via TRANSCRIPT_STRUCTURE_ENABLED."""
    if not transcript_structure_enabled(settings=settings):
        return text.strip()
    return structure_transcript_paragraphs(text, settings=settings)


# Retain German markers for custom prompts and cached outputs from earlier versions.
CORRECTION_PROMPT_MARKERS: tuple[str, ...] = (
    "You receive a rough speech transcript",
    "Typical terms in this context",
    "Known recognition errors in this context",
    "Conversation context",
    "Return continuous prose",
    "Correct obvious mishearings",
    "This is segment",
    "Correct only this segment",
    "Du erhältst ein unsauberes Sprachtranskript",
    "Typische Begriffe in diesem Kontext",
    "Bekannte Falscherkennungen in diesem Kontext",
    "Kontextinformationen zum Gespräch",
    "Gib den Text als fortlaufenden Fließtext zurück",
    "Korrigiere offensichtliche Hörfehler",
    "Dies ist Abschnitt",
    "Korrigiere nur diesen Abschnitt",
)


def looks_like_correction_prompt_echo(text: str) -> bool:
    """Return True when model output likely echoes the correction prompt."""
    normalized = text.strip()
    if not normalized:
        return False
    marker_hits = sum(1 for marker in CORRECTION_PROMPT_MARKERS if marker in normalized)
    return marker_hits >= 2

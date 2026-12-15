"""Segments."""

from __future__ import annotations

import re


def split_transcript_for_correction(transcript: str, max_chars: int) -> list[str]:
    if max_chars <= 0 or len(transcript) <= max_chars:
        return [transcript]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    sentences = re.split(r"(?<=[.!?])\s+", transcript.strip())

    def flush_current() -> None:
        nonlocal current, current_len
        if current:
            chunks.append(" ".join(current).strip())
            current = []
            current_len = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            flush_current()
            words = sentence.split()
            word_chunk: list[str] = []
            word_len = 0
            for word in words:
                projected = word_len + len(word) + (1 if word_chunk else 0)
                if word_chunk and projected > max_chars:
                    chunks.append(" ".join(word_chunk).strip())
                    word_chunk = []
                    word_len = 0
                word_chunk.append(word)
                word_len += len(word) + (1 if word_len else 0)
            if word_chunk:
                chunks.append(" ".join(word_chunk).strip())
            continue

        projected = current_len + len(sentence) + (1 if current else 0)
        if current and projected > max_chars:
            flush_current()
        current.append(sentence)
        current_len += len(sentence) + (1 if current_len else 0)

    flush_current()
    return chunks or [transcript]

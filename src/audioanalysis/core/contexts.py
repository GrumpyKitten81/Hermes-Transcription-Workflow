"""Contexts."""

from __future__ import annotations

import re
from typing import Any

from audioanalysis.core.identifiers import safe_report_id
from audioanalysis.core.transcript import (
    TranscriptContext,
)


def parse_transcript_context(item: dict[str, Any]) -> TranscriptContext:
    context_id = safe_report_id(str(item.get("id", "")))
    label = str(item.get("label", "")).strip()
    classification_hint = str(item.get("classification_hint", "")).strip()
    if not label or not classification_hint:
        raise ValueError(f"Context {context_id} must define label and classification_hint.")

    is_failure = bool(item.get("is_failure", False))
    correction_prompt = str(item.get("correction_prompt", "")).strip()
    if not is_failure and not correction_prompt:
        raise ValueError(
            f"Context {context_id} must define correction_prompt unless is_failure is true."
        )

    raw_terms = item.get("terms", [])
    if raw_terms is None:
        raw_terms = []
    if not isinstance(raw_terms, list):
        raise ValueError(f"Context {context_id} terms must be a list when provided.")
    terms = tuple(str(term).strip() for term in raw_terms if str(term).strip())

    raw_term_corrections = item.get("term_corrections", [])
    if raw_term_corrections is None:
        raw_term_corrections = []
    if not isinstance(raw_term_corrections, list):
        raise ValueError(f"Context {context_id} term_corrections must be a list when provided.")
    term_corrections: list[dict[str, str]] = []
    for correction in raw_term_corrections:
        if not isinstance(correction, dict):
            raise ValueError(f"Context {context_id} term_corrections entries must be objects.")
        wrong = str(correction.get("wrong", "")).strip()
        correct = str(correction.get("correct", "")).strip()
        note = str(correction.get("note", "")).strip()
        if not wrong or not correct:
            raise ValueError(
                f"Context {context_id} term_corrections entries must define wrong and correct."
            )
        item_data = {"wrong": wrong, "correct": correct}
        if note:
            item_data["note"] = note
        term_corrections.append(item_data)

    return TranscriptContext(
        id=context_id,
        label=label,
        classification_hint=classification_hint,
        correction_prompt=correction_prompt,
        terms=terms,
        term_corrections=tuple(term_corrections),
        is_failure=is_failure,
    )


def context_by_id(contexts: list[TranscriptContext]) -> dict[str, TranscriptContext]:
    return {context.id: context for context in contexts}


def build_context_list_for_classification(contexts: list[TranscriptContext]) -> str:
    lines = []
    for context in contexts:
        lines.append(f"- {context.id}: {context.label} — {context.classification_hint}")
    return "\n".join(lines)


def format_context_correction_prompt(context: TranscriptContext) -> str:
    parts = [context.correction_prompt]
    if context.terms:
        term_lines = "\n".join(f"- {term}" for term in context.terms)
        parts.append(f"Typische Begriffe in diesem Kontext:\n{term_lines}")
    if context.term_corrections:
        correction_lines = []
        for correction in context.term_corrections:
            line = f"- {correction['wrong']} -> {correction['correct']}"
            if correction.get("note"):
                line = f"{line} ({correction['note']})"
            correction_lines.append(line)
        parts.append(
            "Bekannte Falscherkennungen in diesem Kontext:\n" + "\n".join(correction_lines)
        )
    return "\n\n".join(parts)


def parse_classified_context_id(
    response_text: str,
    contexts: list[TranscriptContext],
) -> str | None:
    text = response_text.strip().lower()
    if not text:
        return None

    for context in contexts:
        if re.search(rf"\b{re.escape(context.id)}\b", text):
            return context.id

    for token in re.findall(r"[a-z0-9_-]+", text):
        if token in context_by_id(contexts):
            return token
    return None

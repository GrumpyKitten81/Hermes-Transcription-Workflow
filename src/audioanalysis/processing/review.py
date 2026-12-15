"""Diff and heuristic review of raw vs corrected transcript changes."""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Any, Literal

from audioanalysis.processing.quality import (
    _normalize_fragment,
    dedupe_consecutive_sentences,
    remove_repetitive_runs,
    split_sentences,
)

ChangeKind = Literal[
    "duplicate_removal",
    "asr_artifact_removal",
    "correction",
    "suspected_content_loss",
]

CORRECTION_DIFF_FILENAME = "correction_diff.txt"
CORRECTION_REVIEW_JSON_FILENAME = "correction_review.json"
CORRECTION_REVIEW_MD_FILENAME = "correction_review.md"

DUPLICATE_SIMILARITY_THRESHOLD = 0.92
REWRITE_SIMILARITY_THRESHOLD = 0.72
REWRITE_LENGTH_RATIO_THRESHOLD = 0.65
SUSPECTED_BLOCK_WARN_MIN_CHARS = 80
SUSPECTED_BLOCK_MIN_SENTENCES = 3
SUSPECTED_BLOCK_MIN_CHARS = 400
LARGE_DELETION_WARN_CHARS = 800
DELETION_RATIO_WARN = 0.15


@dataclass
class DeletedBlock:
    text: str
    sentence_count: int
    char_count: int
    kind: ChangeKind
    reason: str


@dataclass
class CorrectionReview:
    status: Literal["ok", "review_recommended"]
    raw_sentence_count: int
    cleaned_sentence_count: int
    added_sentence_count: int
    deleted_sentence_count: int
    unchanged_sentence_count: int
    deleted_blocks: list[DeletedBlock] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "metrics": {
                "raw_sentence_count": self.raw_sentence_count,
                "cleaned_sentence_count": self.cleaned_sentence_count,
                "added_sentence_count": self.added_sentence_count,
                "deleted_sentence_count": self.deleted_sentence_count,
                "unchanged_sentence_count": self.unchanged_sentence_count,
            },
            "deleted_blocks": [
                {
                    "kind": block.kind,
                    "reason": block.reason,
                    "sentence_count": block.sentence_count,
                    "char_count": block.char_count,
                    "text_preview": block.text[:240],
                }
                for block in self.deleted_blocks
            ],
            "warnings": self.warnings,
        }


def build_correction_diff(raw: str, cleaned: str) -> str:
    """Return a unified diff between raw and cleaned transcript text."""
    raw_lines = raw.splitlines() or [raw]
    cleaned_lines = cleaned.splitlines() or [cleaned]
    diff_lines = difflib.unified_diff(
        raw_lines,
        cleaned_lines,
        fromfile="transcript.txt",
        tofile="transcript_bereinigt.txt",
        lineterm="",
    )
    return "\n".join(diff_lines)


def _sentence_keys(sentences: list[str]) -> list[str]:
    return [_normalize_fragment(sentence) for sentence in sentences]


def _similarity(left: str, right: str) -> float:
    """Return stable text similarity without SequenceMatcher's long-text autojunk."""
    return difflib.SequenceMatcher(None, left, right, autojunk=False).ratio()


def _is_duplicate_sentence(sentence: str, raw_sentences: list[str], *, index: int) -> bool:
    key = _normalize_fragment(sentence)
    if not key:
        return False
    for other_index, other in enumerate(raw_sentences):
        if other_index == index:
            continue
        other_key = _normalize_fragment(other)
        if key == other_key:
            return True
        if _similarity(key, other_key) >= DUPLICATE_SIMILARITY_THRESHOLD:
            return True
    return False


def _is_asr_artifact(text: str) -> bool:
    collapsed = dedupe_consecutive_sentences(text)
    collapsed = remove_repetitive_runs(collapsed, min_unit=12, min_repeats=3)
    original_len = len(_normalize_fragment(text))
    collapsed_len = len(_normalize_fragment(collapsed))
    if original_len == 0:
        return False
    return collapsed_len < original_len * 0.5


def _has_correction_overlap(
    deleted_text: str,
    cleaned_text: str,
    replacement_text: str | None = None,
) -> bool:
    deleted_key = _normalize_fragment(deleted_text)
    if not deleted_key:
        return False
    if replacement_text:
        replacement_key = _normalize_fragment(replacement_text)
        if replacement_key:
            retained_ratio = len(replacement_key) / len(deleted_key)
            if (
                retained_ratio >= REWRITE_LENGTH_RATIO_THRESHOLD
                and _similarity(deleted_key, replacement_key) >= REWRITE_SIMILARITY_THRESHOLD
            ):
                return True
    if deleted_key in _normalize_fragment(cleaned_text):
        return True
    cleaned_sentences = split_sentences(cleaned_text)
    for cleaned_sentence in cleaned_sentences:
        ratio = _similarity(deleted_key, _normalize_fragment(cleaned_sentence))
        if ratio >= DUPLICATE_SIMILARITY_THRESHOLD:
            return True
    return False


def _classify_deleted_block(
    block_text: str,
    *,
    raw_sentences: list[str],
    raw_sentence_indices: list[int],
    cleaned_text: str,
    replacement_text: str | None = None,
) -> DeletedBlock:
    sentences = split_sentences(block_text)
    sentence_count = len(sentences)
    char_count = len(block_text)

    if any(
        _is_duplicate_sentence(sentence, raw_sentences, index=raw_sentence_indices[pos])
        for pos, sentence in enumerate(sentences)
        if pos < len(raw_sentence_indices)
    ):
        return DeletedBlock(
            text=block_text,
            sentence_count=sentence_count,
            char_count=char_count,
            kind="duplicate_removal",
            reason="Deleted text matches another sentence in the raw transcript.",
        )

    if _is_asr_artifact(block_text):
        return DeletedBlock(
            text=block_text,
            sentence_count=sentence_count,
            char_count=char_count,
            kind="asr_artifact_removal",
            reason="Deleted text looks like repetitive ASR noise.",
        )

    if _has_correction_overlap(block_text, cleaned_text, replacement_text):
        return DeletedBlock(
            text=block_text,
            sentence_count=sentence_count,
            char_count=char_count,
            kind="correction",
            reason="Deleted text appears rewritten in the cleaned transcript.",
        )

    return DeletedBlock(
        text=block_text,
        sentence_count=sentence_count,
        char_count=char_count,
        kind="suspected_content_loss",
        reason="Deleted text is not explained as duplicate, ASR artifact, or rewrite.",
    )


def analyze_correction_changes(raw: str, cleaned: str) -> CorrectionReview:
    """Analyze sentence-level changes between raw and cleaned transcripts."""
    raw_sentences = split_sentences(raw)
    cleaned_sentences = split_sentences(cleaned)
    raw_keys = _sentence_keys(raw_sentences)
    cleaned_keys = _sentence_keys(cleaned_sentences)

    matcher = difflib.SequenceMatcher(None, raw_keys, cleaned_keys, autojunk=False)
    added = 0
    deleted = 0
    unchanged = 0
    deleted_blocks: list[DeletedBlock] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            unchanged += i2 - i1
        elif tag == "insert":
            added += j2 - j1
        elif tag == "delete":
            deleted += i2 - i1
            block_sentences = raw_sentences[i1:i2]
            block_text = " ".join(block_sentences).strip()
            if not block_text:
                continue
            deleted_blocks.append(
                _classify_deleted_block(
                    block_text,
                    raw_sentences=raw_sentences,
                    raw_sentence_indices=list(range(i1, i2)),
                    cleaned_text=cleaned,
                )
            )
        elif tag == "replace":
            deleted += i2 - i1
            added += j2 - j1
            block_sentences = raw_sentences[i1:i2]
            block_text = " ".join(block_sentences).strip()
            if block_text:
                deleted_blocks.append(
                    _classify_deleted_block(
                        block_text,
                        raw_sentences=raw_sentences,
                        raw_sentence_indices=list(range(i1, i2)),
                        cleaned_text=cleaned,
                        replacement_text=" ".join(cleaned_sentences[j1:j2]).strip(),
                    )
                )

    warnings: list[str] = []
    raw_count = len(raw_sentences)
    review_worthy_suspected = [
        block
        for block in deleted_blocks
        if block.kind == "suspected_content_loss"
        and (block.char_count >= SUSPECTED_BLOCK_WARN_MIN_CHARS or block.sentence_count >= 2)
    ]
    suspected_deleted = sum(block.sentence_count for block in review_worthy_suspected)
    if raw_count and suspected_deleted / raw_count > DELETION_RATIO_WARN:
        warnings.append(
            f"{suspected_deleted} of {raw_count} raw sentences look like unexplained removals "
            f"({suspected_deleted / raw_count:.0%})."
        )

    for block in deleted_blocks:
        requires_review = block in review_worthy_suspected
        if requires_review:
            warnings.append(
                "Suspected content loss: "
                f"{block.sentence_count} sentence(s), {block.char_count} chars."
            )
        if block.char_count >= LARGE_DELETION_WARN_CHARS and requires_review:
            warnings.append(
                f"Large deleted block ({block.char_count} chars) without clear duplicate/ASR cause."
            )
        if (
            requires_review
            and block.sentence_count >= SUSPECTED_BLOCK_MIN_SENTENCES
            and block.char_count >= SUSPECTED_BLOCK_MIN_CHARS
        ):
            warnings.append(
                "Deleted block meets size threshold for manual review "
                f"({block.sentence_count} sentences, {block.char_count} chars)."
            )

    status: Literal["ok", "review_recommended"] = "review_recommended" if warnings else "ok"
    return CorrectionReview(
        status=status,
        raw_sentence_count=raw_count,
        cleaned_sentence_count=len(cleaned_sentences),
        added_sentence_count=added,
        deleted_sentence_count=deleted,
        unchanged_sentence_count=unchanged,
        deleted_blocks=deleted_blocks,
        warnings=list(dict.fromkeys(warnings)),
    )


def format_correction_review_markdown(review: CorrectionReview) -> str:
    lines = [
        "# Correction Review",
        "",
        f"Status: **{review.status}**",
        "",
        "## Metrics",
        "",
        f"- Raw sentences: {review.raw_sentence_count}",
        f"- Cleaned sentences: {review.cleaned_sentence_count}",
        f"- Added: {review.added_sentence_count}",
        f"- Deleted: {review.deleted_sentence_count}",
        f"- Unchanged: {review.unchanged_sentence_count}",
        "",
    ]
    if review.deleted_blocks:
        lines.extend(["## Deleted blocks", ""])
        for index, block in enumerate(review.deleted_blocks, start=1):
            preview = block.text[:180].replace("\n", " ")
            if len(block.text) > 180:
                preview += "..."
            lines.append(
                f"{index}. `{block.kind}` — {block.sentence_count} sentence(s), "
                f"{block.char_count} chars. {block.reason}"
            )
            lines.append(f"   Preview: {preview}")
        lines.append("")

    if review.warnings:
        lines.extend(["## Warnings", ""])
        for warning in review.warnings:
            lines.append(f"- {warning}")
        lines.append("")

    lines.append(f"See `{CORRECTION_DIFF_FILENAME}` for the full unified diff.")
    return "\n".join(lines).strip() + "\n"

"""Review."""

from __future__ import annotations

import json
from pathlib import Path

from audioanalysis.processing.review import (
    CORRECTION_DIFF_FILENAME,
    CORRECTION_REVIEW_JSON_FILENAME,
    CORRECTION_REVIEW_MD_FILENAME,
    analyze_correction_changes,
    build_correction_diff,
    format_correction_review_markdown,
)


def write_correction_review(
    run_dir: Path,
    raw: str,
    cleaned: str,
) -> list[str]:
    """Write correction review artifacts and return warning messages."""
    run_dir.mkdir(parents=True, exist_ok=True)
    review = analyze_correction_changes(raw, cleaned)
    diff_text = build_correction_diff(raw, cleaned)

    (run_dir / CORRECTION_DIFF_FILENAME).write_text(
        diff_text + ("\n" if diff_text and not diff_text.endswith("\n") else ""),
        encoding="utf-8",
    )
    (run_dir / CORRECTION_REVIEW_JSON_FILENAME).write_text(
        json.dumps(review.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (run_dir / CORRECTION_REVIEW_MD_FILENAME).write_text(
        format_correction_review_markdown(review),
        encoding="utf-8",
    )
    return review.warnings

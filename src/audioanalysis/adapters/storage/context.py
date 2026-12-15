"""Context."""

from __future__ import annotations

import json
from pathlib import Path

from audioanalysis.core.transcript import (
    ContextClassification,
)
from audioanalysis.processing.correction_prompts import (
    CONTEXT_CLASSIFICATION_FILENAME,
)


def save_context_classification(
    run_dir: Path,
    classification: ContextClassification,
    *,
    json_path: Path | None = None,
) -> Path:
    """Persist context classification for delivery and downstream tooling."""
    artifact_path = run_dir / CONTEXT_CLASSIFICATION_FILENAME
    payload = {
        "context_id": classification.context_id,
        "context_label": classification.label,
    }
    artifact_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if json_path is not None and json_path.is_file():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data["context_id"] = classification.context_id
            data["context_label"] = classification.label
            json_path.write_text(
                json.dumps(data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    return artifact_path

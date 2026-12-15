"""Folders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from audioanalysis.core.ports import ArtifactLayout

FOLDER_CLASSIFICATION_FILENAME = "folder_classification.json"


def save_folder_classification(
    data: dict[str, Any],
    *,
    layout: ArtifactLayout | None = None,
    run_dir: Path | None = None,
) -> Path:
    if layout is not None:
        path = layout.folder_classification_path
    elif run_dir is not None:
        path = run_dir / FOLDER_CLASSIFICATION_FILENAME
    else:
        raise ValueError("layout or run_dir is required")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path

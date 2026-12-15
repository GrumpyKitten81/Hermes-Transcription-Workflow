"""Analysis."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from audioanalysis.core.ports import ArtifactLayout


def save_report(
    content: str,
    output_dir: Path | None = None,
    base_name: str = "",
    *,
    layout: ArtifactLayout | None = None,
) -> Path:
    if layout is not None:
        path = layout.analysis_path
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        if output_dir is None:
            raise ValueError("output_dir is required when layout is not provided")
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{base_name}_analysis_{timestamp}.md"
        path = output_dir / filename
    path.write_text(content + "\n", encoding="utf-8")
    return path

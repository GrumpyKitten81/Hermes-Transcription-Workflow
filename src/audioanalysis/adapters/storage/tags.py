"""Tags."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from audioanalysis.processing.tagging import TAGS_FILENAME


def save_tags(data: dict[str, Any], run_dir: Path) -> Path:
    path = run_dir / TAGS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def apply_tags_to_meta(run_dir: Path, tags_document: dict[str, Any]) -> None:
    meta_path = run_dir / "meta.json"
    meta = read_json(meta_path)
    if not meta:
        return
    title = (tags_document.get("tags") or {}).get("title")
    if title:
        meta["display_title"] = title
    meta["tags_file"] = TAGS_FILENAME
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

"""Copy or move pipeline run folders into taxonomy target folders."""

from __future__ import annotations

import shutil
from pathlib import Path

FOLDER_CLASSIFICATION_FILENAME = "folder_classification.json"
DEFAULT_UNKNOWN_FOLDER = "_unbekannt"


def discover_runs(output_dir: Path) -> list[Path]:
    runs: list[Path] = []
    marker = FOLDER_CLASSIFICATION_FILENAME
    for path in output_dir.rglob(marker):
        runs.append(path.parent)
    return sorted({run.resolve() for run in runs})


def resolve_target_folders(classification: dict, *, multi: bool) -> list[str]:
    primary = classification.get("primary")
    unknown = classification.get("unknown") or {}
    unknown_folder = str(unknown.get("folder") or DEFAULT_UNKNOWN_FOLDER)

    folders: list[str] = []
    if isinstance(primary, dict) and primary.get("assigned"):
        folder = str(primary.get("folder", "")).strip()
        if folder:
            folders.append(folder)

    if multi:
        for candidate in classification.get("candidates", []):
            if not isinstance(candidate, dict):
                continue
            folder = str(candidate.get("folder", "")).strip()
            if folder and folder not in folders:
                folders.append(folder)

    if not folders:
        folders.append(unknown_folder)
    return folders


def copy_run(run_dir: Path, target_root: Path, folder: str, *, move: bool) -> Path:
    destination_parent = target_root / Path(folder)
    if not destination_parent.resolve().is_relative_to(target_root.resolve()):
        raise ValueError(f"Folder is outside the target root: {folder}")
    destination_parent.mkdir(parents=True, exist_ok=True)
    destination = destination_parent / run_dir.name
    suffix = 2
    while destination.exists():
        destination = destination_parent / f"{run_dir.name}_{suffix}"
        suffix += 1

    if move:
        shutil.move(str(run_dir), str(destination))
    else:
        shutil.copytree(run_dir, destination)
    return destination

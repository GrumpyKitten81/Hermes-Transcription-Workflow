#!/usr/bin/env python3
"""Backfill: convert legacy outputs into the per-recording archive + search index.

Legacy sources (any mix, given as positional paths):
  - run folders containing transcript_bereinigt.txt (e.g. OneDrive AudioTransscripts/YYYY/M/D/…)
  - batch delivery zips (delivery_*.zip) that contain several run folders

Every run is copied into a temp folder first, so sources are never modified.
Default is a dry run; pass --apply to write zips and rebuild the index.

"""

from __future__ import annotations

import shutil
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

from audioanalysis.infrastructure.inputs import extract_zip

MARKER = "transcript_bereinigt.txt"
LEGACY_BACKUP_DIR = "_legacy_backup"
SKIP_PARTS = {"_staging", "_cache", "_asr_cache", LEGACY_BACKUP_DIR}


@dataclass
class LegacyRun:
    source: str  # human-readable origin
    run_dir: Path  # readable copy (temp) or original folder
    legacy_item: Path  # folder or batch zip to move aside with --move-legacy


def _is_skipped(path: Path, root: Path) -> bool:
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        parts = path.parts
    return any(part in SKIP_PARTS for part in parts)


def discover_run_dirs(root: Path) -> list[Path]:
    if root.is_dir() and (root / MARKER).is_file():
        return [root]
    if not root.is_dir():
        return []
    return [
        marker.parent
        for marker in sorted(root.rglob(MARKER))
        if not _is_skipped(marker.parent, root)
    ]


def discover_batch_zips(root: Path, archive_dir: Path) -> list[Path]:
    if root.is_file() and root.suffix.lower() == ".zip":
        return [root]
    if not root.is_dir():
        return []
    zips: list[Path] = []
    for path in sorted(root.rglob("*.zip")):
        if _is_skipped(path, root):
            continue
        try:
            path.relative_to(archive_dir)
            if not path.name.startswith("delivery_"):
                continue  # already a per-recording zip in the archive
        except ValueError:
            pass
        zips.append(path)
    return zips


def collect_runs(sources: list[Path], archive_dir: Path, work_dir: Path) -> list[LegacyRun]:
    runs: list[LegacyRun] = []
    for index, source in enumerate(sources):
        source = source.expanduser().resolve()
        for run_dir in discover_run_dirs(source):
            copy = work_dir / f"dir{index}" / run_dir.relative_to(source.parent)
            shutil.copytree(
                run_dir,
                copy,
                ignore=shutil.ignore_patterns("_cache", "_asr_cache"),
                dirs_exist_ok=True,
            )
            runs.append(LegacyRun(str(run_dir), copy, run_dir))
        for batch_zip in discover_batch_zips(source, archive_dir):
            extract_root = work_dir / f"zip{index}" / batch_zip.stem
            try:
                extract_zip(batch_zip, extract_root)
            except (OSError, ValueError, zipfile.BadZipFile) as exc:
                print(f"WARN: unreadable zip skipped: {batch_zip} ({exc})", file=sys.stderr)
                continue
            for run_dir in discover_run_dirs(extract_root):
                runs.append(LegacyRun(f"{batch_zip}!{run_dir.name}", run_dir, batch_zip))
    return runs


def _quality(run: LegacyRun) -> int:
    """Prefer richer copies (meta.json/tags.json present) when names collide."""
    return sum((run.run_dir / name).is_file() for name in ("meta.json", "tags.json"))

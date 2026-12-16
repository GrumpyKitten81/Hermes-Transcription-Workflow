"""Shared, bounded input discovery and ZIP extraction."""

from __future__ import annotations

import re
import shutil
import stat
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

AUDIO_EXTENSIONS = {".mp3", ".m4a", ".mp4", ".wav", ".flac", ".ogg", ".opus", ".aac"}


def extract_zip(
    source: Path, target: Path, *, max_bytes: int = 100 * 1024**3, max_files: int = 10000
) -> None:
    """Reject traversal, links, duplicate paths and oversized archives before writing."""
    target = target.resolve()
    with zipfile.ZipFile(source) as archive:
        if len(archive.infolist()) > max_files:
            raise ValueError("ZIP exceeds the entry count limit")
        names = set()
        total = 0
        for entry in archive.infolist():
            original_name = entry.orig_filename
            path = PurePosixPath(original_name)
            mode = entry.external_attr >> 16
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in original_name
                or re.match(r"^[A-Za-z]:", original_name)
                or stat.S_ISLNK(mode)
                or "\x00" in original_name
                or any(":" in part or part.endswith((".", " ")) for part in path.parts)
                or any(
                    part.split(".")[0].upper() in {
                        "CON", "PRN", "AUX", "NUL",
                        *(f"COM{i}" for i in range(1, 10)),
                        *(f"LPT{i}" for i in range(1, 10)),
                    }
                    for part in path.parts
                )
                or not (target / entry.filename).resolve().is_relative_to(target)
            ):
                raise ValueError(f"Unsafe ZIP member: {entry.filename}")
            name = path.as_posix().casefold()
            if name in names:
                raise ValueError(f"Duplicate ZIP member: {entry.filename}")
            names.add(name)
            total += entry.file_size
            if total > max_bytes:
                raise ValueError("ZIP exceeds the uncompressed size limit")
        for entry in archive.infolist():
            dest = target / entry.filename
            if entry.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out)


@contextmanager
def discover_inputs(sources: list[Path], work_dir: Path, *, excluded_roots=()):
    """Yield (audio path, mirrored input root) pairs without flattening names."""
    files = []
    seen = set()
    for index, source in enumerate(sources):
        source = source.expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(f"Input not found: {source}")
        if source.is_file() and source.suffix.lower() == ".zip":
            root = work_dir / f"input-{index}" / source.stem
            extract_zip(source, root)
            candidates = sorted(root.rglob("*"))
        elif source.is_dir():
            root = source
            candidates = sorted(root.rglob("*"))
        else:
            root = None
            candidates = [source]
        for path in candidates:
            if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
                identity = path.resolve()
                if any(identity == root or root in identity.parents for root in excluded_roots):
                    continue
                if any(p in {"_cache", "_asr_cache", "_staging"} for p in path.parts):
                    continue
                if identity not in seen:
                    seen.add(identity)
                    files.append((path, root))
    if not files:
        raise ValueError("No supported audio files found")
    yield files

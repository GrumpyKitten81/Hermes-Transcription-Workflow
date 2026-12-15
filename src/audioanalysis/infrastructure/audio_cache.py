"""Audio cache."""

from __future__ import annotations

import hashlib
from pathlib import Path

from audioanalysis.core.ports import ArtifactLayout


def get_file_hash(file_path: Path) -> str:
    """Generate a hash for the audio file to create unique chunk identifiers."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()[:32]


def audio_chunks_cache_dir(output_root: Path, audio_path: Path) -> Path:
    """Stable ASR chunk cache keyed by recording; survives new _staging run folders."""
    file_hash = get_file_hash(audio_path)
    chunks_dir = output_root / "_asr_cache" / f"{audio_path.stem}_{file_hash}"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    return chunks_dir


def get_chunks_dir(
    audio_path: Path,
    output_dir: Path,
    *,
    layout: ArtifactLayout | None = None,
) -> Path:
    """Get or create directory for audio chunks."""
    if layout is not None:
        return layout.audio_chunks_dir
    file_hash = get_file_hash(audio_path)
    input_filename = audio_path.stem
    chunks_dir = output_dir / f"chunks_{input_filename}_{file_hash}"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    return chunks_dir

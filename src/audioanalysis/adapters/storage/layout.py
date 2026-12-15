"""Per-recording output directory layout with stable artifact names."""

from __future__ import annotations

import json
import re
import shutil
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

_FOLDER_LOCK = threading.Lock()

LEGACY_TRANSCRIPT_RE = re.compile(
    r"^(?P<recording>.+)_(?P<lang>DE|EN|ES)_(?P<run>\d{8}_\d{6})_transcript\.txt$"
)
LEGACY_BEREINIGT_RE = re.compile(
    r"^(?P<recording>.+)_(?P<lang>DE|EN|ES)_(?P<run>\d{8}_\d{6})_transcript_bereinigt\.txt$"
)
LEGACY_DETAILED_RE = re.compile(
    r"^(?P<recording>.+)_(?P<lang>DE|EN|ES)_(?P<run>\d{8}_\d{6})_detailed\.json$"
)
LEGACY_ANALYSIS_RE = re.compile(
    r"^(?P<recording>.+)_(?P<lang>DE|EN|ES)_(?P<run>\d{8}_\d{6})_"
    r"transcript_bereinigt_analysis_(?P<analysis_run>\d{8}_\d{6})\.md$"
)
LEGACY_REQUIREMENTS_RE = re.compile(
    r"^(?P<recording>.+)_(?P<lang>DE|EN|ES)_(?P<run>\d{8}_\d{6})_"
    r"transcript_bereinigt_requirements_(?P<req_run>\d{8}_\d{6})\.json$"
)


@dataclass(frozen=True)
class RunOutputLayout:
    """Paths for one pipeline run of a single recording."""

    run_dir: Path
    recording_id: str
    run_id: str
    language: str = ""
    output_root: Path | None = None
    audio_path: Path | None = None
    recording_datetime: datetime | None = None
    purpose_label: str = ""
    input_mirror_parts: tuple[str, ...] = ()

    @classmethod
    def for_audio(
        cls,
        output_root: Path,
        audio_path: Path,
        *,
        language: str = "",
        run_id: str | None = None,
        input_root: Path | None = None,
    ) -> RunOutputLayout:
        from audioanalysis.adapters.storage.metadata import parse_recording_datetime

        recording_id = audio_path.stem
        resolved_run_id = run_id or (
            datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:12]
        )
        recording_datetime = parse_recording_datetime(audio_path)
        mirror_parts: tuple[str, ...] = ()
        if input_root is not None:
            try:
                relative = audio_path.resolve().relative_to(input_root.resolve())
                if relative.parent.parts:
                    mirror_parts = relative.parent.parts
            except ValueError:
                mirror_parts = ()
        run_dir = output_root / "_staging" / resolved_run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        layout = cls(
            run_dir=run_dir,
            recording_id=recording_id,
            run_id=resolved_run_id,
            language=language,
            output_root=output_root,
            audio_path=audio_path,
            recording_datetime=recording_datetime,
            input_mirror_parts=mirror_parts,
        )
        layout.cache_dir.mkdir(parents=True, exist_ok=True)
        return layout

    def finalize_recording_folder(self, purpose_slug: str) -> RunOutputLayout:
        with _FOLDER_LOCK:
            return self._finalize_recording_folder(purpose_slug)

    def _finalize_recording_folder(self, purpose_slug: str) -> RunOutputLayout:
        """Move staging output to ``{YYYY-MM-DD}/{HHMMSS}_{slug}/``."""
        from audioanalysis.core.recording import slugify_label

        if self.output_root is None or self.recording_datetime is None:
            return self

        slug = slugify_label(purpose_slug)
        date_dir = self.recording_datetime.strftime("%Y-%m-%d")
        time_part = self.recording_datetime.strftime("%H%M%S")
        folder_name = f"{time_part}_{slug}"
        target_parent = self.output_root
        for part in self.input_mirror_parts:
            target_parent = target_parent / part
        target_parent = target_parent / date_dir
        target_parent.mkdir(parents=True, exist_ok=True)
        target_dir = target_parent / folder_name

        suffix = 2
        while target_dir.exists():
            target_dir = target_parent / f"{folder_name}_{suffix}"
            suffix += 1

        shutil.move(str(self.run_dir), str(target_dir))
        staging_root = self.output_root / "_staging"
        try:
            staging_root.rmdir()
        except OSError:
            pass  # Another recording can still own a staging folder.

        return RunOutputLayout(
            run_dir=target_dir,
            recording_id=target_dir.name,
            run_id=self.run_id,
            language=self.language,
            output_root=self.output_root,
            audio_path=self.audio_path,
            recording_datetime=self.recording_datetime,
            purpose_label=slug,
            input_mirror_parts=self.input_mirror_parts,
        )

    @classmethod
    def for_run_dir(
        cls,
        run_dir: Path,
        *,
        language: str = "",
        recording_id: str | None = None,
        run_id: str | None = None,
    ) -> RunOutputLayout:
        run_dir.mkdir(parents=True, exist_ok=True)
        layout = cls(
            run_dir=run_dir,
            recording_id=recording_id or run_dir.name,
            run_id=run_id or run_dir.name,
            language=language,
        )
        layout.cache_dir.mkdir(parents=True, exist_ok=True)
        return layout

    @classmethod
    def from_run_dir(cls, run_dir: Path) -> RunOutputLayout:
        run_dir = run_dir.resolve()
        return cls(
            run_dir=run_dir,
            recording_id=run_dir.parent.name,
            run_id=run_dir.name,
        )

    @property
    def cache_dir(self) -> Path:
        return self.run_dir / "_cache"

    @property
    def audio_chunks_dir(self) -> Path:
        if self.output_root is not None and self.audio_path is not None:
            from audioanalysis.infrastructure.audio_cache import audio_chunks_cache_dir

            return audio_chunks_cache_dir(self.output_root, self.audio_path)
        return self.cache_dir / "audio_chunks"

    @property
    def chunk_transcripts_dir(self) -> Path:
        return self.cache_dir / "chunk_transcripts"

    @property
    def transcript_path(self) -> Path:
        return self.run_dir / "transcript.txt"

    @property
    def transcript_json_path(self) -> Path:
        return self.run_dir / "transcript.json"

    @property
    def cleaned_transcript_path(self) -> Path:
        return self.run_dir / "transcript_bereinigt.txt"

    @property
    def correction_diff_path(self) -> Path:
        return self.run_dir / "correction_diff.txt"

    @property
    def correction_review_json_path(self) -> Path:
        return self.run_dir / "correction_review.json"

    @property
    def correction_review_md_path(self) -> Path:
        return self.run_dir / "correction_review.md"

    @property
    def analysis_path(self) -> Path:
        return self.run_dir / "analysis.md"

    @property
    def requirements_path(self) -> Path:
        return self.run_dir / "requirements.json"

    @property
    def folder_classification_path(self) -> Path:
        return self.run_dir / "folder_classification.json"

    @property
    def topic_classification_path(self) -> Path:
        return self.run_dir / "topic_classification.json"

    @property
    def meta_path(self) -> Path:
        return self.run_dir / "meta.json"

    @property
    def execution_report_path(self) -> Path:
        return self.run_dir / "execution_report.json"

    def find_transcript_id_files(self) -> list[Path]:
        from audioanalysis.adapters.storage.identity import TRANSCRIPT_ID_GLOB

        return sorted(self.run_dir.glob(TRANSCRIPT_ID_GLOB))

    def write_meta(self, data: dict[str, Any]) -> None:
        payload = {
            "recording_id": self.recording_id,
            "run_id": self.run_id,
            "language": self.language,
            **data,
        }
        if self.recording_datetime is not None:
            payload.setdefault(
                "recording_date",
                self.recording_datetime.strftime("%Y-%m-%d"),
            )
            payload.setdefault(
                "recording_time",
                self.recording_datetime.strftime("%H:%M:%S"),
            )
        if self.purpose_label:
            payload.setdefault("purpose_label", self.purpose_label)
        if self.audio_path is not None:
            payload.setdefault("original_audio_path", str(self.audio_path))
            payload.setdefault("original_audio_stem", self.audio_path.stem)
        self.meta_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def cleaned_transcript_path_for(transcript_path: Path) -> Path:
    """Map a raw transcript path to its cleaned sibling."""
    if transcript_path.name == "transcript.txt":
        return transcript_path.with_name("transcript_bereinigt.txt")
    if transcript_path.name.endswith("_transcript.txt"):
        return transcript_path.with_name(
            transcript_path.name.replace("_transcript.txt", "_transcript_bereinigt.txt")
        )
    return transcript_path.with_name(f"{transcript_path.stem}_bereinigt{transcript_path.suffix}")


def _legacy_run_dir(output_root: Path, recording: str, run: str) -> Path:
    return output_root / recording / run


def _recording_from_chunks_dir(name: str) -> str | None:
    if not name.startswith("chunks_"):
        return None
    rest = name[len("chunks_") :]
    recording, _, file_hash = rest.rpartition("_")
    if not recording or len(file_hash) != 8:
        return None
    return recording


def _discover_runs(output_root: Path) -> dict[tuple[str, str], dict[str, Path]]:
    runs: dict[tuple[str, str], dict[str, Path]] = {}
    for recording_dir in sorted(output_root.iterdir()):
        if not recording_dir.is_dir() or recording_dir.name.startswith("chunks_"):
            continue
        for run_dir in sorted(recording_dir.iterdir()):
            if run_dir.is_dir():
                runs.setdefault((recording_dir.name, run_dir.name), {})
    return runs


def reorganize_legacy_output(output_root: Path, *, dry_run: bool = False) -> list[Path]:
    """Move flat legacy artifacts into ``{recording}/{run}/`` folders."""
    if not output_root.is_dir():
        return []

    moved: list[Path] = []
    runs = _discover_runs(output_root)

    def register(recording: str, run: str, kind: str, path: Path) -> None:
        runs.setdefault((recording, run), {})[kind] = path

    for path in sorted(output_root.iterdir()):
        if not path.is_file():
            continue
        for pattern, kind in (
            (LEGACY_TRANSCRIPT_RE, "transcript"),
            (LEGACY_BEREINIGT_RE, "bereinigt"),
            (LEGACY_DETAILED_RE, "json"),
            (LEGACY_ANALYSIS_RE, "analysis"),
            (LEGACY_REQUIREMENTS_RE, "requirements"),
        ):
            match = pattern.match(path.name)
            if match:
                register(match.group("recording"), match.group("run"), kind, path)
                break

    for (recording, run), artifacts in sorted(runs.items()):
        target_dir = _legacy_run_dir(output_root, recording, run)
        mapping = {
            "transcript": target_dir / "transcript.txt",
            "bereinigt": target_dir / "transcript_bereinigt.txt",
            "json": target_dir / "transcript.json",
            "analysis": target_dir / "analysis.md",
            "requirements": target_dir / "requirements.json",
        }
        if not dry_run:
            target_dir.mkdir(parents=True, exist_ok=True)
            (target_dir / "_cache").mkdir(exist_ok=True)
        for kind, source in artifacts.items():
            dest = mapping[kind]
            if dry_run:
                print(f"would move {source} -> {dest}")
            else:
                if dest.exists():
                    dest.unlink()
                shutil.move(str(source), str(dest))
            moved.append(dest)

    for path in list(output_root.iterdir()):
        if not path.is_dir() or not path.name.endswith("_chunks"):
            continue
        recording = path.name[: -len("_chunks")]
        matching = [(rec, run) for rec, run in runs if rec == recording]
        if not matching:
            continue
        for rec, run in matching:
            target = _legacy_run_dir(output_root, rec, run) / "_cache" / "chunk_transcripts"
            if dry_run:
                print(f"would move chunk dir {path} -> {target}")
            else:
                target.mkdir(parents=True, exist_ok=True)
                for item in path.iterdir():
                    dest = target / item.name
                    if dest.exists():
                        continue
                    shutil.copy2(str(item), str(dest))
            moved.append(target)
        if not dry_run and path.is_dir():
            shutil.rmtree(path)
        continue

    for path in list(output_root.iterdir()):
        if not path.is_dir() or not path.name.startswith("chunks_"):
            continue
        recording = _recording_from_chunks_dir(path.name)
        if not recording:
            continue
        matching = [(rec, run) for rec, run in runs if rec == recording]
        if not matching:
            continue
        for rec, run in matching:
            target = _legacy_run_dir(output_root, rec, run) / "_cache" / "audio_chunks"
            if dry_run:
                print(f"would move audio chunks {path} -> {target}")
            else:
                target.mkdir(parents=True, exist_ok=True)
                for item in path.iterdir():
                    dest = target / item.name
                    if dest.exists():
                        continue
                    shutil.copy2(str(item), str(dest))
            moved.append(target)
        if not dry_run and path.is_dir():
            shutil.rmtree(path)

    return moved

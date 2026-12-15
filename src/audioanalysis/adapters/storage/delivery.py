"""Build delivery zip archives from completed pipeline run outputs."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from audioanalysis.adapters.storage.identity import TRANSCRIPT_ID_GLOB
from audioanalysis.core.recording import slugify_label
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

DELIVERY_INFO_FILENAME = "delivery_info.txt"

DEFAULT_DELIVERY_ARTIFACTS: tuple[str, ...] = (
    "transcript.txt",
    "transcript_bereinigt.txt",
    "context_classification.json",
    "folder_classification.json",
    "topic_classification.json",
    "correction_diff.txt",
    "correction_review.json",
    "correction_review.md",
    "analysis.md",
    "requirements.json",
    "tags.json",
    "meta.json",
    "execution_report.json",
)

ARCHIVE_DIR_ENV = "AUDIOANALYSIS_ARCHIVE_DIR"
RUN_DIR_NAME_RE = re.compile(r"^(?P<time>\d{6})_(?P<slug>.+?)(?:_\d+)?$")
DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _normalize_since(since: datetime | None) -> datetime | None:
    if since is None:
        return None
    if since.tzinfo is None:
        return since.replace(tzinfo=timezone.utc)
    return since.astimezone(timezone.utc)


def discover_completed_runs(
    output_dir: Path,
    *,
    since: datetime | None = None,
    marker: str = "transcript_bereinigt.txt",
) -> list[Path]:
    """Return run directories that contain a cleaned transcript marker file."""
    if not output_dir.is_dir():
        return []

    normalized_since = _normalize_since(since)
    run_dirs: list[Path] = []
    for marker_path in sorted(output_dir.rglob(marker)):
        if not marker_path.is_file():
            continue
        if normalized_since is not None:
            modified = datetime.fromtimestamp(marker_path.stat().st_mtime, tz=timezone.utc)
            if modified < normalized_since:
                continue
        run_dirs.append(marker_path.parent)
    return run_dirs


def _default_origin_platform() -> str:
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return sys.platform


def format_delivery_info(
    *,
    origin_platform: str,
    output_dir: Path,
    input_root: Path | None = None,
    origin_script: str | None = None,
    created_at: datetime | None = None,
) -> str:
    """Return plain-text metadata describing where and when the zip was built."""
    created = created_at or datetime.now().astimezone()
    lines = [
        f"platform: {origin_platform}",
        f"created_at: {created.isoformat(timespec='seconds')}",
        f"output_dir: {output_dir.resolve()}",
    ]
    if input_root is not None:
        lines.append(f"input_root: {input_root.resolve()}")
    if origin_script:
        lines.append(f"script: {origin_script}")
    return "\n".join(lines) + "\n"


def unavailable_evaluation_artifacts(run_dir: Path) -> set[Path]:
    manifest = read_json(run_dir / "evaluations/index.json")
    return {
        run_dir / name
        for entry in manifest.get("evaluations", {}).values()
        if entry.get("status") != "ok"
        for name in entry.get("artifacts", {}).values()
    }


def evaluation_artifacts(run_dir: Path) -> list[Path]:
    """Publish declared successful outputs; never include arbitrary caches or stale files."""
    manifest_path = run_dir / "evaluations/index.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return []
    manifest = read_json(manifest_path)
    files = [manifest_path]
    for entry in manifest.get("evaluations", {}).values():
        if entry.get("status") != "ok":
            continue
        for name in entry.get("artifacts", {}).values():
            relative = Path(name)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or relative.parts[:1] != ("evaluations",)
            ):
                continue
            path = run_dir / relative
            if (
                path.is_file()
                and run_dir.resolve() in path.resolve().parents
                and not path.is_symlink()
            ):
                files.append(path)
    return sorted(set(files))


def build_delivery_zip(
    output_dir: Path,
    zip_path: Path,
    *,
    since: datetime | None = None,
    artifacts: tuple[str, ...] = DEFAULT_DELIVERY_ARTIFACTS,
    origin_platform: str | None = None,
    input_root: Path | None = None,
    origin_script: str | None = None,
    run_dirs: list[Path] | None = None,
) -> Path | None:
    """Collect selected run artifacts into a zip archive."""
    output_dir = output_dir.resolve()
    zip_path = zip_path.resolve()
    run_dirs = discover_completed_runs(output_dir, since=since) if run_dirs is None else run_dirs
    if not run_dirs:
        return None

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()

    with tempfile.TemporaryDirectory(prefix="delivery-staging-") as staging_name:
        staging_root = Path(staging_name)
        for run_dir in run_dirs:
            try:
                relative = run_dir.relative_to(output_dir)
            except ValueError:
                relative = Path(run_dir.name)
            dest_dir = staging_root / relative
            dest_dir.mkdir(parents=True, exist_ok=True)
            unavailable = unavailable_evaluation_artifacts(run_dir)
            for artifact in artifacts:
                source = run_dir / artifact
                if source.is_file() and source not in unavailable:
                    shutil.copy2(source, dest_dir / artifact)
            for source in evaluation_artifacts(run_dir):
                target = dest_dir / source.relative_to(run_dir)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            for tid_path in sorted(run_dir.glob(TRANSCRIPT_ID_GLOB)):
                if tid_path.is_file():
                    shutil.copy2(tid_path, dest_dir / tid_path.name)

        info_path = staging_root / DELIVERY_INFO_FILENAME
        info_path.write_text(
            format_delivery_info(
                origin_platform=origin_platform or _default_origin_platform(),
                output_dir=output_dir,
                input_root=input_root,
                origin_script=origin_script,
            ),
            encoding="utf-8",
        )

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(staging_root.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(staging_root).as_posix())

    return zip_path


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _run_transcript_id(run_dir: Path, meta: dict) -> str:
    tid = str(meta.get("transcript_id", "")).strip()
    if tid:
        return tid
    for tid_path in sorted(run_dir.glob(TRANSCRIPT_ID_GLOB)):
        return tid_path.stem
    return ""


def recording_zip_name(run_dir: Path) -> tuple[str, str, str, str]:
    """Return ``(year, month, day, zip_name)`` for a run folder.

    Name pattern: ``{YYYY-MM-DD}_{HHMM}_{slug}_{TID}.zip`` (TID omitted when unknown).
    """
    meta = read_json(run_dir / "meta.json")
    date = str(meta.get("recording_date", "")).strip()
    time = str(meta.get("recording_time", "")).replace(":", "").strip()
    slug = str(meta.get("purpose_label", "")).strip()

    name_match = RUN_DIR_NAME_RE.match(run_dir.name)
    if not date and DATE_DIR_RE.match(run_dir.parent.name):
        date = run_dir.parent.name
    if not time and name_match:
        time = name_match.group("time")
    if not slug:
        slug = name_match.group("slug") if name_match else run_dir.name
    if not date:
        modified = datetime.fromtimestamp((run_dir / "transcript_bereinigt.txt").stat().st_mtime)
        date = modified.strftime("%Y-%m-%d")
        time = time or modified.strftime("%H%M%S")

    parts = [date, (time or "000000")[:4], slugify_label(slug) or "gespraech"]
    tid = _run_transcript_id(run_dir, meta)
    if tid:
        parts.append(tid)
    year, month, day = date[:4], date[5:7], date[8:10]
    return year, month, day, "_".join(parts) + ".zip"


def recording_zip_path(run_dir: Path, archive_root: Path) -> Path:
    year, month, day, name = recording_zip_name(run_dir)
    return archive_root / year / month / day / name


def build_recording_zip(
    run_dir: Path,
    archive_root: Path,
    *,
    artifacts: tuple[str, ...] = DEFAULT_DELIVERY_ARTIFACTS,
    origin_platform: str | None = None,
    origin_script: str | None = None,
) -> Path:
    """Pack one run folder into ``archive_root/YYYY/MM/DD/<name>.zip`` (replaces existing)."""
    run_dir = run_dir.resolve()
    zip_path = recording_zip_path(run_dir, archive_root)
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    members: list[Path] = [run_dir / artifact for artifact in artifacts]
    members.extend(sorted(run_dir.glob(TRANSCRIPT_ID_GLOB)))
    members.extend(evaluation_artifacts(run_dir))
    unavailable = unavailable_evaluation_artifacts(run_dir)
    info = format_delivery_info(
        origin_platform=origin_platform or _default_origin_platform(),
        output_dir=run_dir,
        origin_script=origin_script,
    )

    tmp_path = zip_path.with_name(zip_path.name + ".tmp")
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        seen: set[str] = set()
        for path in members:
            relative = path.relative_to(run_dir).as_posix()
            if path.is_file() and relative not in seen and path not in unavailable:
                seen.add(relative)
                archive.write(path, relative)
        archive.writestr(DELIVERY_INFO_FILENAME, info)
    os.replace(tmp_path, zip_path)
    return zip_path


def build_recording_zips(
    output_dir: Path,
    archive_root: Path,
    *,
    since: datetime | None = None,
    artifacts: tuple[str, ...] = DEFAULT_DELIVERY_ARTIFACTS,
    origin_platform: str | None = None,
    origin_script: str | None = None,
) -> list[Path]:
    """Build one zip per completed run under ``output_dir``."""
    created: list[Path] = []
    for run_dir in discover_completed_runs(output_dir.resolve(), since=since):
        if "_staging" in run_dir.parts:
            continue
        created.append(
            build_recording_zip(
                run_dir,
                archive_root,
                artifacts=artifacts,
                origin_platform=origin_platform,
                origin_script=origin_script,
            )
        )
    return created


def resolve_archive_dir(
    explicit: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> Path | None:
    configured = str(explicit) if explicit is not None else settings.get(ARCHIVE_DIR_ENV, "")
    if configured.strip().lower() in {"", "false", "off", "0"}:
        return None
    return Path(configured).expanduser()


def default_delivery_zip_path(output_dir: Path, input_root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    input_leaf = input_root.name or "input"
    return output_dir / f"delivery_{input_leaf}_{stamp}.zip"

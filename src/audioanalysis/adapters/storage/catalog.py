"""
Cross-recording search index built from per-recording archive zips.

The index is a derived artifact: it is rebuilt from scratch on every call by
reading only small metadata files from each zip. Concurrent writers (Windows
and macOS syncing into the same OneDrive folder) therefore cannot corrupt it
permanently — the next rebuild fixes it.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from datetime import date
from pathlib import Path
from typing import Any, Iterable

from audioanalysis.adapters.storage.delivery import (
    DELIVERY_INFO_FILENAME,
)

INDEX_CSV_NAME = "transcripts_index.csv"
INDEX_JSONL_NAME = "transcripts_index.jsonl"

ZIP_NAME_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})_(?P<time>\d{4})_(?P<slug>.+?)(?:_(?P<tid>TID-\d{8}-\d{4}))?$"
)
WEEKDAYS_DE = ("Mo", "Di", "Mi", "Do", "Fr", "Sa", "So")
LIST_SEPARATOR = ", "

CSV_COLUMNS: tuple[str, ...] = (
    "tid",
    "datum",
    "uhrzeit",
    "wochentag",
    "dauer_min",
    "titel",
    "kontext",
    "kategorie",
    "ordner",
    "confidence",
    "schlagworte",
    "personen",
    "projekte",
    "systeme",
    "kurzfassung",
    "entscheidungen",
    "aufgaben",
    "sprache",
    "plattform",
    "zip_pfad",
    "original_datei",
)

METADATA_MEMBERS = (
    "meta.json",
    "tags.json",
    "context_classification.json",
    "folder_classification.json",
    DELIVERY_INFO_FILENAME,
)


def _warn_skipped(source: str, reason: object) -> None:
    print(f"WARN: index skips {source}: {reason}", file=sys.stderr)


def _read_member(archive: zipfile.ZipFile, name: str) -> str | None:
    if name not in archive.namelist():
        return None
    try:
        return archive.read(name).decode("utf-8")
    except UnicodeDecodeError as exc:
        _warn_skipped(f"{archive.filename}:{name}", exc)
        return None


def _read_json_member(archive: zipfile.ZipFile, name: str) -> dict[str, Any]:
    raw = _read_member(archive, name)
    if raw is None:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        _warn_skipped(f"{archive.filename}:{name}", exc)
        return {}
    return data if isinstance(data, dict) else {}


def _parse_info(raw: str | None) -> dict[str, str]:
    info: dict[str, str] = {}
    for line in (raw or "").splitlines():
        key, sep, value = line.partition(":")
        if sep:
            info[key.strip()] = value.strip()
    return info


def _join(values: Any) -> str:
    if isinstance(values, list):
        return LIST_SEPARATOR.join(str(item) for item in values if str(item).strip())
    return str(values or "")


def _weekday(iso_date: str) -> str:
    try:
        return WEEKDAYS_DE[date.fromisoformat(iso_date).weekday()]
    except ValueError:
        return ""


def _context_from_id(context_id: str) -> str:
    return context_id.replace("_", " ") if context_id else ""


def is_recording_zip(archive: zipfile.ZipFile) -> bool:
    """Per-recording zips keep their files at the archive root."""
    names = archive.namelist()
    return "transcript_bereinigt.txt" in names or "meta.json" in names


def entry_from_zip(zip_path: Path, archive_root: Path) -> dict[str, Any] | None:
    try:
        with zipfile.ZipFile(zip_path) as archive:
            if not is_recording_zip(archive):
                return None
            meta = _read_json_member(archive, "meta.json")
            tags_doc = _read_json_member(archive, "tags.json")
            context = _read_json_member(archive, "context_classification.json")
            folders = _read_json_member(archive, "folder_classification.json")
            info = _parse_info(_read_member(archive, DELIVERY_INFO_FILENAME))
            tid_members = [
                name for name in archive.namelist() if re.fullmatch(r"TID-\d{8}-\d{4}\.txt", name)
            ]
    except (OSError, zipfile.BadZipFile) as exc:
        _warn_skipped(str(zip_path), exc)
        return None

    name_match = ZIP_NAME_RE.match(zip_path.stem)
    tags = tags_doc.get("tags") or {}
    primary = folders.get("primary") or {}

    iso_date = str(meta.get("recording_date") or (name_match.group("date") if name_match else ""))
    time_raw = str(meta.get("recording_time") or "")
    if not time_raw and name_match:
        hhmm = name_match.group("time")
        time_raw = f"{hhmm[:2]}:{hhmm[2:]}"
    tid = str(meta.get("transcript_id") or "")
    if not tid and tid_members:
        tid = tid_members[0][:-4]
    if not tid and name_match and name_match.group("tid"):
        tid = name_match.group("tid")

    duration = meta.get("audio_duration_s")
    duration_min = round(float(duration) / 60, 1) if isinstance(duration, (int, float)) else ""

    title = (
        tags.get("title")
        or meta.get("display_title")
        or str(
            meta.get("purpose_label") or (name_match.group("slug") if name_match else "")
        ).replace("-", " ")
    )
    context_id = str(context.get("context_id") or meta.get("transcript_context_id") or "")
    context_label = str(
        context.get("context_label") or meta.get("context_label") or _context_from_id(context_id)
    )
    confidence = primary.get("confidence")

    try:
        relative = zip_path.relative_to(archive_root).as_posix()
    except ValueError:
        relative = zip_path.as_posix()

    original = str(meta.get("original_audio_stem") or "")
    if not original and meta.get("original_file"):
        original = Path(str(meta["original_file"])).stem

    return {
        "tid": tid,
        "datum": iso_date,
        "uhrzeit": time_raw[:5],
        "wochentag": _weekday(iso_date),
        "dauer_min": duration_min,
        "titel": title,
        "kontext": context_label,
        "kategorie": str(primary.get("category_label") or ""),
        "ordner": str(primary.get("folder") or ""),
        "confidence": confidence if isinstance(confidence, (int, float)) else "",
        "schlagworte": tags.get("keywords") or [],
        "personen": tags.get("persons") or [],
        "projekte": tags.get("projects") or [],
        "systeme": tags.get("systems") or [],
        "kurzfassung": str(tags.get("summary") or ""),
        "entscheidungen": tags.get("decisions") or [],
        "aufgaben": tags.get("action_items") or [],
        "sprache": str(meta.get("language") or ""),
        "plattform": info.get("platform", ""),
        "zip_pfad": relative,
        "original_datei": original,
    }


def iter_recording_zips(archive_root: Path) -> Iterable[Path]:
    for path in sorted(archive_root.rglob("*.zip")):
        if path.name.startswith("delivery_") or any(
            part.startswith(("_", ".")) for part in path.relative_to(archive_root).parts[:-1]
        ):
            continue
        yield path


def collect_entries(archive_roots: list[Path]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for root in archive_roots:
        if not root.is_dir():
            raise FileNotFoundError(f"archive root not found: {root}")
        for zip_path in iter_recording_zips(root):
            entry = entry_from_zip(zip_path, root)
            if entry is None:
                continue
            key = entry["tid"] or entry["zip_pfad"]
            if key in seen:
                continue
            seen.add(key)
            entries.append(entry)
    entries.sort(key=lambda item: (item["datum"], item["uhrzeit"], item["zip_pfad"]), reverse=True)
    return entries


def _publish(tmp: Path, path: Path, timeout: float = 20.0) -> None:
    """Move tmp over path via a killable subprocess.

    OneDrive's fileproviderd intermittently wedges destructive syscalls
    (rename-over-existing AND unlink) on files with pending sync state — the
    syscall then never returns. Running publish in a child process bounds the
    wait; failure is raised so the caller retries in the next batch run.
    """
    variants = (
        # preferred: unlink first (replace-over-existing wedged on 2026-11-26)
        "import os,sys;t,p=sys.argv[1:3]\n" "os.path.lexists(p) and os.unlink(p)\nos.replace(t,p)",
        # fallback: straight replace (worked 2026-11-26 00:14)
        "import os,sys;t,p=sys.argv[1:3]\nos.replace(t,p)",
    )
    last_error: Exception | None = None
    for code in variants:
        try:
            subprocess.run(
                [sys.executable, "-c", code, str(tmp), str(path)],
                timeout=timeout,
                check=True,
                capture_output=True,
            )
            return
        except Exception as exc:  # TimeoutExpired, CalledProcessError
            last_error = exc
    raise RuntimeError(
        f"Konnte Index nicht veröffentlichen ({path}): {last_error}. "
        "Wird im nächsten Batch-Lauf erneut versucht."
    )


def _atomic_write(path: Path, content: str, *, encoding: str) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(content, encoding=encoding, newline="")
    _publish(tmp, path)


def render_csv(entries: list[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(CSV_COLUMNS),
        delimiter=";",
        quoting=csv.QUOTE_MINIMAL,
        lineterminator="\r\n",
    )
    writer.writeheader()
    for entry in entries:
        row = {}
        for column in CSV_COLUMNS:
            value = entry.get(column, "")
            if isinstance(value, list):
                value = _join(value)
            elif isinstance(value, float):
                value = f"{value:g}".replace(".", ",")
            row[column] = value
        writer.writerow(row)
    return buffer.getvalue()


def render_jsonl(entries: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries)


def build_index(
    archive_root: Path,
    *,
    extra_roots: list[Path] | None = None,
    index_dir: Path | None = None,
) -> tuple[Path, Path, int]:
    """Rebuild ``transcripts_index.csv``/``.jsonl``; returns paths and entry count."""
    roots = [archive_root, *(extra_roots or [])]
    entries = collect_entries(roots)
    target = index_dir or archive_root
    target.mkdir(parents=True, exist_ok=True)
    csv_path = target / INDEX_CSV_NAME
    jsonl_path = target / INDEX_JSONL_NAME
    # utf-8-sig: BOM so Excel (de-DE) detects UTF-8 and the ';' separator works.
    _atomic_write(csv_path, render_csv(entries), encoding="utf-8-sig")
    _atomic_write(jsonl_path, render_jsonl(entries), encoding="utf-8")
    return csv_path, jsonl_path, len(entries)

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

from audioanalysis.adapters.storage.catalog import (
    INDEX_CSV_NAME,
    _atomic_write,
    _publish,
    build_index,
    collect_entries,
)
from audioanalysis.adapters.storage.delivery import (
    build_recording_zip,
    build_recording_zips,
    recording_zip_name,
)


def _make_run(
    root: Path,
    date: str,
    folder: str,
    *,
    tid: str,
    with_meta: bool = True,
    tags: dict | None = None,
    settings=None,
    services=None,
) -> Path:
    run_dir = root / date / folder
    (run_dir / "_cache").mkdir(parents=True)
    (run_dir / "_cache" / "chunk.txt").write_text("cache", encoding="utf-8")
    (run_dir / "transcript.txt").write_text("roh", encoding="utf-8")
    (run_dir / "transcript_bereinigt.txt").write_text("bereinigt", encoding="utf-8")
    (run_dir / f"{tid}.txt").write_text(tid + "\n", encoding="utf-8")
    (run_dir / "context_classification.json").write_text(
        json.dumps({"context_id": "geschaeftlich_softdev", "context_label": "Geschäftlich"}),
        encoding="utf-8",
    )
    (run_dir / "folder_classification.json").write_text(
        json.dumps(
            {
                "primary": {
                    "folder": "Meetings/Daily",
                    "category_label": "Meetings",
                    "confidence": 0.95,
                }
            }
        ),
        encoding="utf-8",
    )
    if with_meta:
        hhmmss = folder.split("_", 1)[0]
        (run_dir / "meta.json").write_text(
            json.dumps(
                {
                    "recording_date": date,
                    "recording_time": f"{hhmmss[:2]}:{hhmmss[2:4]}:{hhmmss[4:]}",
                    "purpose_label": folder.split("_", 1)[1],
                    "transcript_id": tid,
                    "language": "DE",
                    "audio_duration_s": 754.0,
                    "original_audio_stem": f"{date.replace('-', '')}_{hhmmss}_Sprache",
                }
            ),
            encoding="utf-8",
        )
    if tags is not None:
        (run_dir / "tags.json").write_text(json.dumps({"tags": tags}), encoding="utf-8")
    return run_dir


def test_recording_zip_name_from_meta_and_fallback(tmp_path: Path):
    with_meta = _make_run(tmp_path, "2026-11-05", "095229_jour-fix", tid="TID-20261105-0952")
    without = _make_run(
        tmp_path, "2026-11-05", "101500_ohne-meta_2", tid="TID-20261105-1015", with_meta=False
    )
    assert recording_zip_name(with_meta) == (
        "2026",
        "11",
        "05",
        "2026-11-05_0952_jour-fix_TID-20261105-0952.zip",
    )
    assert recording_zip_name(without)[3] == "2026-11-05_1015_ohne-meta_TID-20261105-1015.zip"


def test_publish_replaces_existing_and_raises_on_hang(tmp_path: Path):
    target = tmp_path / "index.csv"
    target.write_text("old")
    tmp_file = tmp_path / "index.new"
    tmp_file.write_text("new")
    _publish(tmp_file, target, timeout=10)
    assert target.read_text() == "new"
    assert not tmp_file.exists()


def test_atomic_write_roundtrip(tmp_path: Path):
    target = tmp_path / "idx.jsonl"
    _atomic_write(target, "a\n", encoding="utf-8")
    _atomic_write(target, "b\n", encoding="utf-8")
    assert target.read_text() == "b\n"
    assert not list(tmp_path.glob("*.tmp"))


def test_build_recording_zip_flat_without_cache_and_replaces(tmp_path: Path):
    run_dir = _make_run(tmp_path / "out", "2026-11-25", "095229_test", tid="TID-20261125-0952")
    archive = tmp_path / "archive"

    first = build_recording_zip(run_dir, archive)
    second = build_recording_zip(run_dir, archive)

    assert (
        first
        == second
        == archive / "2026" / "11" / "25" / "2026-11-25_0952_test_TID-20261125-0952.zip"
    )
    with zipfile.ZipFile(first) as zf:
        names = set(zf.namelist())
    assert {"transcript_bereinigt.txt", "meta.json", "TID-20261125-0952.txt"} <= names
    assert "delivery_info.txt" in names
    assert not any("_cache" in name for name in names)
    assert len(list((archive / "2026" / "11" / "25").iterdir())) == 1


def test_build_recording_zips_skips_staging(tmp_path: Path):
    out = tmp_path / "out"
    _make_run(out, "2026-11-25", "095229_a", tid="TID-20261125-0952")
    _make_run(out / "_staging", "20261125_100000", "x_y", tid="TID-20261125-1000")
    created = build_recording_zips(out, tmp_path / "archive")
    assert len(created) == 1


def test_build_index_csv_and_jsonl(tmp_path: Path):
    out = tmp_path / "out"
    archive = tmp_path / "archive"
    _make_run(
        out,
        "2026-11-25",
        "095229_jour-fix",
        tid="TID-20261125-0952",
        tags={
            "title": "Jour fixe: Übergabe Salden",
            "summary": "Kurzfassung; mit Semikolon.",
            "keywords": ["saldenübernahme", "migration"],
            "persons": ["Jürgen"],
        },
    )
    _make_run(out, "2026-11-24", "130000_old", tid="TID-20261124-1300")
    build_recording_zips(out, archive)
    # a legacy batch zip must be ignored by the index
    (archive / "delivery_recordings_20261125.zip").write_bytes(b"")

    csv_path, jsonl_path, count = build_index(archive)
    assert count == 2
    assert csv_path == archive / INDEX_CSV_NAME

    raw = csv_path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter=";"))
    assert rows[0]["datum"] == "2026-11-25"  # newest first
    assert rows[0]["titel"] == "Jour fixe: Übergabe Salden"
    assert rows[0]["schlagworte"] == "saldenübernahme, migration"
    assert rows[0]["kurzfassung"] == "Kurzfassung; mit Semikolon."
    assert rows[0]["wochentag"] == "Mi"
    assert rows[0]["dauer_min"] == "12,6"
    assert rows[0]["ordner"] == "Meetings/Daily"
    assert rows[1]["titel"] == "old"  # falls back to slug without tags

    entries = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert entries[0]["personen"] == ["Jürgen"]

    # idempotent rebuild
    assert build_index(archive)[2] == 2
    assert len(collect_entries([archive])) == 2

from __future__ import annotations

import os
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from audioanalysis.adapters.storage.delivery import (
    DEFAULT_DELIVERY_ARTIFACTS,
    DELIVERY_INFO_FILENAME,
    build_delivery_zip,
    discover_completed_runs,
)


def _touch(path: Path, *, when: datetime, settings=None, services=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"content:{path.name}\n", encoding="utf-8")
    epoch = when.timestamp()
    os.utime(path, (epoch, epoch))


def test_discover_completed_runs_filters_by_since(tmp_path: Path):
    run_old = tmp_path / "2026-07-13" / "100046_meeting"
    run_new = tmp_path / "2026-07-13" / "120037_meeting"
    now = datetime.now(timezone.utc)
    _touch(run_old / "transcript_bereinigt.txt", when=now - timedelta(hours=2))
    _touch(run_new / "transcript_bereinigt.txt", when=now - timedelta(minutes=5))

    since = now - timedelta(hours=1)
    runs = discover_completed_runs(tmp_path, since=since)
    assert runs == [run_new]


def test_build_delivery_zip_includes_selected_artifacts(tmp_path: Path):
    run_dir = tmp_path / "2026-07-13" / "131551_informationen-geben"
    now = datetime.now(timezone.utc)
    for artifact in DEFAULT_DELIVERY_ARTIFACTS:
        _touch(run_dir / artifact, when=now)
    _touch(run_dir / "TID-20260713-1315.txt", when=now)

    zip_path = tmp_path / "delivery_test.zip"
    created = build_delivery_zip(tmp_path, zip_path)
    assert created == zip_path

    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
        assert "2026-07-13/131551_informationen-geben/transcript.txt" in names
        assert "2026-07-13/131551_informationen-geben/transcript_bereinigt.txt" in names
        assert "2026-07-13/131551_informationen-geben/context_classification.json" in names
        assert "2026-07-13/131551_informationen-geben/analysis.md" in names
        assert "2026-07-13/131551_informationen-geben/requirements.json" in names
        assert "2026-07-13/131551_informationen-geben/TID-20260713-1315.txt" in names
        assert DELIVERY_INFO_FILENAME in names
        info = archive.read(DELIVERY_INFO_FILENAME).decode("utf-8")
        assert "platform:" in info
        assert "created_at:" in info
        assert "output_dir:" in info


def test_build_delivery_zip_records_origin_metadata(tmp_path: Path):
    run_dir = tmp_path / "2026-07-13" / "131551_informationen-geben"
    now = datetime.now(timezone.utc)
    _touch(run_dir / "transcript_bereinigt.txt", when=now)

    zip_path = tmp_path / "delivery_test.zip"
    input_root = tmp_path / "input-folder"
    created = build_delivery_zip(
        tmp_path,
        zip_path,
        origin_platform="windows",
        input_root=input_root,
        origin_script="audioanalysis run",
    )
    assert created == zip_path

    with zipfile.ZipFile(zip_path) as archive:
        info = archive.read(DELIVERY_INFO_FILENAME).decode("utf-8")
    assert "platform: windows" in info
    assert "input_root:" in info
    assert "script: audioanalysis run" in info


def test_build_delivery_zip_preserves_explicit_legacy_artifacts(tmp_path: Path):
    # Existing results remain deliverable even though no current workflow creates these files.
    run_dir = tmp_path / "2026-07-13" / "131551_informationen-geben"
    now = datetime.now(timezone.utc)
    artifacts = (
        "transcript_llm_roh.txt",
        "transcript_whisper_roh.txt",
        "transcript_bereinigt.txt",
        "analysis.md",
    )
    for artifact in artifacts:
        _touch(run_dir / artifact, when=now)

    zip_path = tmp_path / "delivery_test.zip"
    created = build_delivery_zip(tmp_path, zip_path, artifacts=artifacts)

    assert created == zip_path
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())
    assert "2026-07-13/131551_informationen-geben/transcript_llm_roh.txt" in names
    assert "2026-07-13/131551_informationen-geben/transcript_whisper_roh.txt" in names

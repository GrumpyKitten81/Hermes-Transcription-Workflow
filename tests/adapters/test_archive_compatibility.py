"""Compatibility cases use only synthetic, temporary archives."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from audioanalysis.adapters.storage.catalog import entry_from_zip
from audioanalysis.adapters.storage.delivery import build_recording_zip
from audioanalysis.adapters.storage.migration import collect_runs


def _zip(path: Path, members: dict[str, str], *, settings=None, services=None) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return path


def test_current_flat_recording_zip(tmp_path: Path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "transcript_bereinigt.txt").write_text("Synthetic text", encoding="utf-8")
    (run / "meta.json").write_text(
        json.dumps(
            {
                "recording_date": "2020-01-02",
                "recording_time": "03:04:05",
                "transcript_id": "TID-20200102-0304",
                "display_title": "Synthetic",
            }
        ),
        encoding="utf-8",
    )
    (run / "tags.json").write_text(json.dumps({"tags": {"title": "Tagged"}}), encoding="utf-8")
    root = tmp_path / "archive"
    path = build_recording_zip(run, root)
    entry = entry_from_zip(path, root)
    assert entry is not None
    assert (entry["datum"], entry["uhrzeit"], entry["tid"], entry["titel"]) == (
        "2020-01-02",
        "03:04",
        "TID-20200102-0304",
        "Tagged",
    )


@pytest.mark.parametrize(
    "members, expected_tid",
    [
        (
            {"transcript_bereinigt.txt": "Synthetic", "TID-20200102-0304.txt": ""},
            "TID-20200102-0304",
        ),
        ({"meta.json": "{}"}, "TID-20200102-0304"),
        ({"transcript_bereinigt.txt": "Synthetic", "meta.json": "{"}, "TID-20200102-0304"),
    ],
)
def test_older_flat_variants_use_filename_and_marker_fallbacks(
    tmp_path: Path, members: dict[str, str], expected_tid: str
):
    path = _zip(tmp_path / "2020-01-02_0304_example_TID-20200102-0304.zip", members)
    entry = entry_from_zip(path, tmp_path)
    assert entry is not None
    assert (entry["datum"], entry["uhrzeit"], entry["titel"], entry["tid"]) == (
        "2020-01-02",
        "03:04",
        "example",
        expected_tid,
    )
    assert entry["schlagworte"] == []


def test_nested_batch_requires_migration(tmp_path: Path):
    path = _zip(
        tmp_path / "delivery_synthetic.zip",
        {
            "batch/first/transcript_bereinigt.txt": "Synthetic one",
            "batch/second/transcript_bereinigt.txt": "Synthetic two",
            "batch/_cache/transcript_bereinigt.txt": "Ignored",
        },
    )
    assert entry_from_zip(path, tmp_path) is None
    work = tmp_path / "work"
    work.mkdir()
    runs = collect_runs([path], tmp_path / "archive", work)
    assert sorted(run.run_dir.name for run in runs) == ["first", "second"]
    assert all((run.run_dir / "transcript_bereinigt.txt").is_file() for run in runs)

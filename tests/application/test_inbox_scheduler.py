import json
import subprocess
from pathlib import Path

import pytest

from audioanalysis.adapters import scheduler
from audioanalysis.application import inbox
from audioanalysis.bootstrap import build_services
from audioanalysis.config.environment import capture_settings


def configuration(tmp_path, **settings):
    source = tmp_path / "source"
    source.mkdir()
    path = tmp_path / "workflow.json"
    data = {
        "output_dir": "output",
        "archive_dir": "archive",
        "run_profile": "profile.json",
        "inbox": {
            "source": "source",
            "start_date": "2000-01-01",
            "state_dir": "state",
            "stable_seconds": 0,
        },
    }
    data.update(settings)
    path.write_text(json.dumps(data))
    (tmp_path / "profile.json").write_text("{}")
    return path, source


def test_inbox_confirms_successes_and_retries_only_failures(tmp_path, monkeypatch):
    path, source = configuration(tmp_path)
    for folder in ("one", "two"):
        (source / folder).mkdir()
        (source / folder / "same.wav").write_bytes(folder.encode())
    calls = []

    def batch(sources, config, *, settings=None, services=None):
        audio = sources[0]
        calls.append((audio, config.output_dir))
        failed = audio.parent.name == "two" and len(calls) == 2
        return {"status": "partial" if failed else "completed", "files": []}

    monkeypatch.setattr(inbox, "run_batch", batch)
    assert (
        inbox.run_inbox(path, settings=capture_settings(), services=build_services())["status"]
        == "partial"
    )
    assert (
        inbox.run_inbox(path, settings=capture_settings(), services=build_services())["status"]
        == "completed"
    )
    assert len(calls) == 3
    assert calls[0][1] != calls[1][1]
    assert calls[1][0] == calls[2][0]
    assert all(p.exists() for p in (source / "one/same.wav", source / "two/same.wav"))
    assert (
        inbox.run_inbox(path, settings=capture_settings(), services=build_services())["processed"]
        == []
    )


def test_inbox_waits_for_stable_files(tmp_path, monkeypatch):
    path, source = configuration(tmp_path)
    data = json.loads(path.read_text())
    data["inbox"]["stable_seconds"] = 60
    path.write_text(json.dumps(data))
    audio = source / "growing.wav"
    audio.write_bytes(b"first")
    monkeypatch.setattr(
        inbox, "run_batch", lambda *_, settings=None, services=None: pytest.fail("must wait")
    )
    assert (
        len(
            inbox.run_inbox(path, settings=capture_settings(), services=build_services())["pending"]
        )
        == 1
    )
    audio.write_bytes(b"more data")
    assert (
        len(
            inbox.run_inbox(path, settings=capture_settings(), services=build_services())["pending"]
        )
        == 1
    )


def test_delivery_retry_reuses_completed_run(tmp_path, monkeypatch):
    path, source = configuration(tmp_path)
    (source / "a.wav").write_bytes(b"a")
    run = tmp_path / "completed-run"
    run.mkdir()
    calls = []
    monkeypatch.setattr(
        inbox,
        "run_batch",
        lambda *_, settings=None, services=None: {
            "status": "partial",
            "files": [{"status": "ok", "run_dir": str(run)}],
        },
    )
    assert (
        inbox.run_inbox(path, settings=capture_settings(), services=build_services())["status"]
        == "partial"
    )
    monkeypatch.setattr(
        inbox,
        "run_batch",
        lambda *_, settings=None, services=None: pytest.fail("ASR must not repeat"),
    )
    monkeypatch.setattr(
        inbox, "deliver_runs", lambda *args, settings=None, services=None: calls.append(args)
    )
    assert (
        inbox.run_inbox(path, settings=capture_settings(), services=build_services())["status"]
        == "completed"
    )
    assert calls[0][0] == [run]


def test_launchd_default_calendar_is_weekdays_nine_to_nineteen():
    intervals = scheduler.calendar_intervals({})
    assert len(intervals) == 55
    assert {v["Weekday"] for v in intervals} == {1, 2, 3, 4, 5}
    assert {v["Hour"] for v in intervals} == set(range(9, 20))


def test_scheduler_install_does_not_activate_without_switch(tmp_path, monkeypatch):
    path, _ = configuration(tmp_path)
    monkeypatch.setattr(scheduler.sys, "platform", "darwin")
    monkeypatch.setattr(scheduler.os, "getuid", lambda: 501, raising=False)
    monkeypatch.setattr(Path, "home", lambda *, settings=None, services=None: tmp_path)
    calls = []

    def run(command, **_):
        calls.append(command)
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(scheduler.subprocess, "run", run)
    result = scheduler.install(path, settings=capture_settings())
    assert not result["activated"] and not calls
    import plistlib

    plist = plistlib.loads(Path(result["plist"]).read_bytes())
    assert plist["ProgramArguments"][-1] == str(path.resolve())
    assert Path(plist["ProgramArguments"][0]).is_absolute()
    assert plist["RunAtLoad"] is False
    assert "StartCalendarInterval" in plist
    scheduler.install(path, activate=True, settings=capture_settings())
    assert any("bootstrap" in c for c in calls)

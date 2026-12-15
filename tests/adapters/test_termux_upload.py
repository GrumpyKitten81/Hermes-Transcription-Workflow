import json
import time

import pytest

from audioanalysis.adapters.termux import analysis as termux_watch
from audioanalysis.adapters.termux import upload as termux_watch_upload
from audioanalysis.adapters.termux.analysis import ProcessedState, RcloneError
from audioanalysis.adapters.termux.upload import process_upload_file
from audioanalysis.config.environment import capture_settings


class FakeRemote:
    remote = "drive"

    def __init__(self, *, settings=None, services=None):
        self.content = None

    def objects(self, path, *, settings=None, services=None):
        if self.content is None:
            return []
        import hashlib

        return [
            {
                "Name": path.rsplit("/", 1)[-1],
                "ID": "1",
                "Size": len(self.content),
                "Hashes": {"SHA-256": hashlib.sha256(self.content).hexdigest()},
            }
        ]

    def upload(self, source, path, *, settings=None, services=None):
        self.content = source.read_bytes()


def setup_workflow(tmp_path, monkeypatch, *, delete=False, settings=None, services=None):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    state = ProcessedState(tmp_path / "state.json", delete_original=delete)
    notifier = termux_watch.Notifier(use_android_notifications=False)
    remote = FakeRemote()
    monkeypatch.setattr(termux_watch_upload, "wait_for_stable_file", lambda *a, **k: None)
    monkeypatch.setattr(termux_watch.safe, "RcloneRemote", lambda *a, **k: remote)
    monkeypatch.setenv("TERMUX_OUTPUT_DIR", str(tmp_path / "output"))
    return audio, state, notifier, remote


def test_process_upload_file_success(tmp_path, monkeypatch):
    audio, state, notifier, remote = setup_workflow(tmp_path, monkeypatch, delete=True)
    monkeypatch.setattr(termux_watch, "detect_language", lambda **k: pytest.fail("analysis called"))
    monkeypatch.setattr(
        termux_watch, "transcribe_audio", lambda **k: pytest.fail("analysis called")
    )
    process_upload_file(audio, state, notifier, settings=capture_settings())
    assert remote.content == b"audio"
    assert not audio.exists()
    entry = next(iter(json.loads(state.path.read_text())["processed"].values()))
    assert entry["status"] == "success" and entry["upload_only"] is True
    assert entry["backup_status"] == "verified" and entry["deletion_status"] == "deleted"


def test_process_upload_file_retries_on_transient_rclone_error(tmp_path, monkeypatch):
    audio, state, notifier, remote = setup_workflow(tmp_path, monkeypatch, delete=True)
    original = termux_watch_upload.secure_backup
    attempts = []

    def flaky(*args, settings=None, services=None):
        attempts.append(1)
        if len(attempts) < 3:
            raise RcloneError("rclone timed out after 120s (copy)")
        return original(*args)

    monkeypatch.setattr(termux_watch_upload, "secure_backup", flaky)
    monkeypatch.setattr(time, "sleep", lambda seconds, *, settings=None, services=None: None)
    monkeypatch.setenv("TERMUX_MAX_RETRIES", "2")
    process_upload_file(audio, state, notifier, settings=capture_settings())
    assert len(attempts) == 3 and remote.content == b"audio" and not audio.exists()
    assert "retry" in next((tmp_path / "output").iterdir()).joinpath("run.log").read_text().lower()


def test_failure_handler_keeps_original_without_mail(tmp_path, monkeypatch):
    audio, state, notifier, _ = setup_workflow(tmp_path, monkeypatch, delete=True)
    monkeypatch.setattr(
        termux_watch_upload,
        "finish_backup",
        lambda *a, settings=None, services=None: (_ for _ in ()).throw(
            RcloneError("verification failed")
        ),
    )
    monkeypatch.setattr(termux_watch, "send_mail", lambda **k: pytest.fail("mail called"))
    monkeypatch.setenv("TERMUX_MAX_RETRIES", "0")
    process_upload_file(audio, state, notifier, settings=capture_settings())
    assert audio.exists()
    entry = next(iter(json.loads(state.path.read_text())["processed"].values()))
    assert entry.get("deletion_status") != "deleted"


def test_process_upload_file_retries_final_verification(tmp_path, monkeypatch):
    audio, state, notifier, _ = setup_workflow(tmp_path, monkeypatch, delete=True)
    original = termux_watch_upload.finish_backup
    attempts = []

    def flaky(*args, settings=None, services=None):
        attempts.append(1)
        if len(attempts) == 1:
            raise RcloneError("rclone timed out after 120s (list)")
        return original(*args)

    monkeypatch.setattr(termux_watch_upload, "finish_backup", flaky)
    monkeypatch.setattr(time, "sleep", lambda seconds, *, settings=None, services=None: None)
    monkeypatch.setenv("TERMUX_MAX_RETRIES", "1")
    process_upload_file(audio, state, notifier, settings=capture_settings())
    assert len(attempts) == 2 and not audio.exists()


def test_process_upload_file_failure_before_backup_keeps_local_file(tmp_path, monkeypatch):
    audio, state, notifier, remote = setup_workflow(tmp_path, monkeypatch, delete=True)
    monkeypatch.setattr(
        remote,
        "upload",
        lambda *a, settings=None, services=None: (_ for _ in ()).throw(OSError("copy failed")),
    )
    monkeypatch.setattr(termux_watch, "send_mail", lambda **k: pytest.fail("mail called"))
    monkeypatch.setenv("TERMUX_MAX_RETRIES", "0")
    process_upload_file(audio, state, notifier, settings=capture_settings())
    assert audio.exists()
    entry = next(iter(json.loads(state.path.read_text())["processed"].values()))
    assert entry["status"] == "failed" and entry["backup_status"] == "unverified"

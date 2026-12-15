import errno
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from audioanalysis.adapters.termux import backup as safe
from audioanalysis.config.environment import capture_settings


class FakeRemote:
    remote = "drive"

    def __init__(self, content=None, *, hashes=True, settings=None, services=None):
        self.content = content
        self.hashes = hashes
        self.uploads = 0

    def objects(self, path, *, settings=None, services=None):
        if self.content is None:
            return []
        hashes = {"SHA-256": hashlib.sha256(self.content).hexdigest()} if self.hashes else {}
        return [
            {"Name": Path(path).name, "ID": "object-1", "Size": len(self.content), "Hashes": hashes}
        ]

    def upload(self, source, path, *, settings=None, services=None):
        self.uploads += 1
        self.content = source.read_bytes()

    def readback_hash(self, path, *, settings=None, services=None):
        return hashlib.sha256(self.content).hexdigest()


@pytest.mark.parametrize("value", ["", "false", "no", "invalid", "2"])
def test_default_keeps_original_and_invalid_delete_env(value):
    assert not safe.deletion_enabled(env=value, settings=capture_settings())


def test_delete_opt_in_and_keep_original_overrides_env():
    assert safe.deletion_enabled(env="true", settings=capture_settings())
    assert safe.deletion_enabled(delete=True, env="false", settings=capture_settings())
    assert not safe.deletion_enabled(
        delete=True, keep=True, env="true", settings=capture_settings()
    )


def test_remote_checksum_and_confirmed_copy_reused(tmp_path):
    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    remote = FakeRemote(b"audio")
    result = safe.ensure_remote_copy(source, remote, "date/audio")
    assert result.status == "verified"
    assert result.object_id == "object-1"
    assert remote.uploads == 0


def test_same_size_different_content_conflict_does_not_overwrite(tmp_path):
    source = tmp_path / "audio"
    source.write_bytes(b"abc")
    remote = FakeRemote(b"xyz")
    assert safe.ensure_remote_copy(source, remote, "audio").status == "conflict"
    assert remote.uploads == 0


def test_different_tail_after_first_mib(tmp_path):
    source = tmp_path / "audio"
    source.write_bytes(b"a" * 1048576 + b"b")
    assert (
        safe.verify_remote(source, FakeRemote(b"a" * 1048576 + b"c"), "audio").status == "conflict"
    )


def test_checksum_unavailable_remote_readback(tmp_path):
    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    assert (
        safe.verify_remote(source, FakeRemote(b"audio", hashes=False), "audio").status == "verified"
    )


def test_ambiguous_remote(tmp_path):
    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    remote = FakeRemote(b"audio")
    objects = remote.objects("audio")
    remote.objects = lambda path, *, settings=None, services=None: objects * 2
    assert safe.verify_remote(source, remote, "audio").status == "conflict"


def test_upload_success_verification_failed_keeps_original(tmp_path):
    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    remote = FakeRemote()
    remote.objects = lambda path, *, settings=None, services=None: []
    result = safe.ensure_remote_copy(source, remote, "audio")
    assert result.status != "verified"
    assert source.exists()


def test_deletes_only_after_verified_remote_and_persisted_status(tmp_path, monkeypatch):
    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    state = safe.SafeState(tmp_path / "state.json")
    state.update(
        "key",
        processing_status="success",
        processing_identity=safe.asdict(safe.fingerprint(source)[0]),
    )
    original_unlink = Path.unlink

    def check_unlink(path, *args, **kwargs):
        if path == source:
            saved = safe.SafeState(state.path).get("key")
            assert saved["processing_status"] == "success"
            assert saved["backup_status"] == "verified"
            assert saved["deletion_status"] == "pending"
            assert saved["verification"]["object_id"] == "object-1"
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", check_unlink)
    assert (
        safe.finish_verified_backup(
            source, state, "key", FakeRemote(b"audio"), "audio", delete=True
        ).status
        == "verified"
    )
    assert not source.exists()
    assert safe.SafeState(state.path).get("key")["deletion_status"] == "deleted"


def test_state_write_failure_keeps_original(tmp_path, monkeypatch):
    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    state = safe.SafeState(tmp_path / "state.json")
    state.update(
        "key",
        processing_status="success",
        processing_identity=safe.asdict(safe.fingerprint(source)[0]),
    )
    monkeypatch.setattr(
        safe,
        "atomic_write",
        lambda *a, settings=None, services=None: (_ for _ in ()).throw(OSError("disk")),
    )
    assert (
        safe.finish_verified_backup(
            source, state, "key", FakeRemote(b"audio"), "audio", delete=True
        ).status
        == "unverified"
    )
    assert source.exists()


def test_corrupt_state_and_legacy_state(tmp_path):
    path = tmp_path / "state"
    path.write_text("{")
    with pytest.raises(safe.StateError):
        safe.SafeState(path)
    path.write_text(json.dumps({"processed": {"x": {"status": "success"}}}))
    assert not safe.SafeState(path).is_processed("x")


def test_failed_state_is_retryable(tmp_path):
    state = safe.SafeState(tmp_path / "state")
    state.update("x", processing_status="failed")
    assert not state.is_processed("x")


def test_stable_wait_timeout(tmp_path):
    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    with pytest.raises(TimeoutError):
        safe.wait_for_stable_file(source, stable_seconds=1, timeout=0, poll_seconds=0)


def test_restart_before_delete_replaced_source_is_retained(tmp_path):
    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    state = safe.SafeState(tmp_path / "state")
    identity, _ = safe.fingerprint(source)
    state.update(
        "key",
        processing_status="success",
        processing_identity=safe.asdict(identity),
        deletion_status="pending",
        source_identity=safe.asdict(identity),
    )
    source.unlink()
    source.write_bytes(b"audio")
    result = safe.finish_verified_backup(
        source, state, "key", FakeRemote(b"audio"), "audio", delete=True
    )
    assert result.status == "unverified"
    assert source.exists()


def test_remote_changed_during_verification(tmp_path):
    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    remote = FakeRemote(b"audio")
    first = remote.objects("audio")
    calls = iter([first, [{**first[0], "ID": "other"}]])
    remote.objects = lambda path, *, settings=None, services=None: next(calls)
    assert safe.verify_remote(source, remote, "audio").status == "unverified"


def test_remote_identity_required(tmp_path):
    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    remote = FakeRemote(b"audio")
    objects = remote.objects("audio")
    del objects[0]["ID"]
    remote.objects = lambda path, *, settings=None, services=None: objects
    assert safe.verify_remote(source, remote, "audio").status == "unverified"


def test_restart_after_upload_and_restart_after_verification(tmp_path):
    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    remote = FakeRemote()
    assert safe.ensure_remote_copy(source, remote, "audio").status == "verified"
    state = safe.SafeState(tmp_path / "state")
    state.update(
        "key",
        processing_status="success",
        processing_identity=safe.asdict(safe.fingerprint(source)[0]),
    )
    assert safe.finish_verified_backup(source, state, "key", remote, "audio").status == "verified"
    restarted = safe.SafeState(state.path)
    assert (
        safe.finish_verified_backup(source, restarted, "key", remote, "audio", delete=True).status
        == "verified"
    )
    assert remote.uploads == 1 and not source.exists()


def test_restart_after_delete(tmp_path):
    state = safe.SafeState(tmp_path / "state")
    state.update("key", processing_status="success", deletion_status="pending")
    result = safe.finish_verified_backup(
        tmp_path / "missing", safe.SafeState(state.path), "key", FakeRemote(), "audio", delete=True
    )
    assert result.status == "unverified"
    assert state.get("key")["deletion_status"] == "deleted"


def test_duplicate_events_confirmed_copy_reused(tmp_path):
    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    remote = FakeRemote()
    for _ in range(2):
        assert safe.ensure_remote_copy(source, remote, "audio").status == "verified"
    assert remote.uploads == 1


def test_concurrent_state_writers(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "state"

    def write(i, *, settings=None, services=None):
        safe.SafeState(path).update(str(i), processing_status="success")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(30)))
    assert len(safe.SafeState(path).data["processed"]) == 30


@pytest.mark.parametrize("shared_storage", [False, True])
def test_concurrent_watchers(tmp_path, monkeypatch, shared_storage):
    import time
    from concurrent.futures import ThreadPoolExecutor

    if shared_storage:
        original_lock = safe.file_lock

        @contextmanager
        def lock(path):
            if path.name == ".audioanalysis-watch.lock":
                try:
                    raise OSError(errno.ENOSYS, "Function not implemented")
                except OSError as exc:
                    raise RuntimeError("Lock failed") from exc
            with original_lock(path):
                yield

        monkeypatch.setattr(safe, "file_lock", lock)
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

    active = []

    def run(_, *, settings=None, services=None):
        with safe.watch_lock(tmp_path):
            assert not active
            active.append(1)
            time.sleep(0.01)
            active.pop()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(8)))


def test_atomic_state_write(tmp_path):
    path = tmp_path / "state"
    safe.atomic_write(path, {"processed": {"x": {"status": "success"}}})
    assert json.loads(path.read_text())["processed"]["x"]["status"] == "success"
    assert not list(tmp_path.glob(".state.*"))


def test_state_replace_failure(tmp_path, monkeypatch):
    path = tmp_path / "state"
    path.write_text('{"old": true}')
    monkeypatch.setattr(
        safe.os,
        "replace",
        lambda *a, settings=None, services=None: (_ for _ in ()).throw(OSError("replace")),
    )
    with pytest.raises(OSError):
        safe.atomic_write(path, {"new": True})
    assert json.loads(path.read_text()) == {"old": True}
    assert not list(tmp_path.glob(".state.*"))


def test_state_fsync_failure(tmp_path, monkeypatch):
    path = tmp_path / "state"
    path.write_text('{"old": true}')
    monkeypatch.setattr(
        safe.os,
        "fsync",
        lambda *a, settings=None, services=None: (_ for _ in ()).throw(OSError("fsync")),
    )
    with pytest.raises(OSError):
        safe.atomic_write(path, {"new": True})
    assert json.loads(path.read_text()) == {"old": True}


def test_transfer_timeout(tmp_path):
    import subprocess

    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    remote = FakeRemote()

    def timeout(source, path, *, settings=None, services=None):
        remote.content = source.read_bytes()
        raise subprocess.TimeoutExpired("rclone", 1)

    remote.upload = timeout
    assert safe.ensure_remote_copy(source, remote, "audio").status == "verified"
    assert source.exists()


def test_verification_timeout_and_remote_error(tmp_path):
    import subprocess

    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    remote = FakeRemote(b"audio")
    for error in (subprocess.TimeoutExpired("rclone", 1), OSError("remote error")):

        def fail(path, *, settings=None, services=None):
            raise error

        remote.objects = fail
        assert safe.verify_remote(source, remote, "audio").status == "unverified"
        assert source.exists()


def test_growing_recording(tmp_path, monkeypatch):
    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    ticks = iter([0, 0.5, 1, 1.5, 2])
    monkeypatch.setattr(safe.time, "monotonic", lambda *, settings=None, services=None: next(ticks))
    monkeypatch.setattr(
        safe.time,
        "sleep",
        lambda seconds, *, settings=None, services=None: source.write_bytes(
            source.read_bytes() + b"x"
        ),
    )
    with pytest.raises(TimeoutError):
        safe.wait_for_stable_file(source, stable_seconds=1, timeout=1.5, poll_seconds=0.5)


def test_source_changed_during_hash(tmp_path, monkeypatch):
    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    original = safe._stat
    calls = []

    def changed(path, *, settings=None, services=None):
        calls.append(1)
        result = original(path)
        return result if len(calls) == 1 else (result[0] + 1, *result[1:])

    monkeypatch.setattr(safe, "_stat", changed)
    with pytest.raises(safe.SourceChangedError):
        safe.fingerprint(source)


def test_source_changed_during_upload(tmp_path):
    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    remote = FakeRemote()

    def upload(path, target, *, settings=None, services=None):
        remote.content = path.read_bytes()
        path.write_bytes(b"changed")

    remote.upload = upload
    assert safe.ensure_remote_copy(source, remote, "audio").status == "unverified"
    assert source.exists()


def test_source_replaced_before_delete(tmp_path):
    test_restart_before_delete_replaced_source_is_retained(tmp_path)


def test_same_name_conflict(tmp_path):
    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    remote = FakeRemote(b"different")
    assert safe.ensure_remote_copy(source, remote, "audio").status == "conflict"
    assert remote.uploads == 0 and source.exists()


def test_failure_handler_keeps_original(tmp_path):
    source = tmp_path / "audio"
    source.write_bytes(b"audio")
    state = safe.SafeState(tmp_path / "state")
    state.update("key", processing_status="failed")
    result = safe.finish_verified_backup(
        source, state, "key", FakeRemote(b"audio"), "audio", delete=True
    )
    assert result.status == "unverified"
    assert source.exists() and not state.is_processed("key")


def _fake_rclone_lsjson_missing(
    monkeypatch, returncode=3, stderr=b"directory not found", *, settings=None, services=None
):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        assert cmd[0] == "rclone" and cmd[1] == "lsjson"
        raise safe.subprocess.CalledProcessError(returncode, cmd, output=b"", stderr=stderr)

    monkeypatch.setattr(safe.subprocess, "run", fake_run)
    return calls


def test_directory_not_found_lists_as_missing(monkeypatch):
    calls = _fake_rclone_lsjson_missing(monkeypatch)
    remote = safe.RcloneRemote("drive")
    assert remote.objects("AudioWorkflow/2026-12-03/rec/audio.m4a") == []
    assert calls


def test_other_rclone_list_error_still_raises(monkeypatch):
    _fake_rclone_lsjson_missing(monkeypatch, returncode=1, stderr=b"remote not found")
    remote = safe.RcloneRemote("drive")
    with pytest.raises(safe.subprocess.CalledProcessError):
        remote.objects("AudioWorkflow/2026-12-03/rec/audio.m4a")


def test_first_upload_in_new_folder_end_to_end(monkeypatch, tmp_path):
    # A brand-new date folder: lsjson fails with exit 3 until the object exists.
    stored = {}

    class RealishRemote(safe.RcloneRemote):
        def _run(self, *args, settings=None, services=None):
            if args[0] == "lsjson":
                if not stored:
                    raise safe.subprocess.CalledProcessError(
                        3, ["rclone", "lsjson"], output=b"", stderr=b"directory not found"
                    )
                payload = [
                    {
                        "Name": "audio.m4a",
                        "ID": "obj-1",
                        "Size": len(stored["content"]),
                        "Hashes": {"SHA-256": hashlib.sha256(stored["content"]).hexdigest()},
                    }
                ]
                return json.dumps(payload).encode()
            if args[0] == "copyto":
                stored["content"] = Path(args[1]).read_bytes()
                return b""
            raise AssertionError(f"unexpected rclone call: {args[0]}")

    source = tmp_path / "audio.m4a"
    source.write_bytes(b"first in folder")
    target = "AudioWorkflow/2026-12-03/rec/audio.m4a"
    result = safe.ensure_remote_copy(source, RealishRemote("drive"), target)
    assert result.status == "verified"
    assert stored["content"] == b"first in folder"


def test_delete_opt_in_cli_flags_both_watchers():
    from audioanalysis.adapters.termux import analysis as termux_watch
    from audioanalysis.adapters.termux import upload as termux_watch_upload

    for module in (termux_watch, termux_watch_upload):
        default = module.parse_args([])
        assert default.delete_original_after_verified_backup is False
        assert default.keep_original is False
        opted = module.parse_args(["--delete-original-after-verified-backup"])
        assert opted.delete_original_after_verified_backup is True
        kept = module.parse_args(["--delete-original-after-verified-backup", "--keep-original"])
        assert kept.keep_original is True


def test_termux_imports_do_not_require_posix_fcntl():
    import subprocess
    import sys

    code = """
import builtins
original = builtins.__import__
def without_fcntl(name, *args, **kwargs):
    if name == 'fcntl':
        raise ModuleNotFoundError("No module named 'fcntl'")
    return original(name, *args, **kwargs)
builtins.__import__ = without_fcntl
from audioanalysis.adapters.termux import analysis, backup, upload
from audioanalysis.cli import main
"""
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_atomic_state_write_without_windows_directory_fsync(tmp_path, monkeypatch):
    from types import SimpleNamespace

    def reject_directory_open(*args):
        pytest.fail("Windows cannot open directories for fsync")

    monkeypatch.setattr(
        safe,
        "os",
        SimpleNamespace(
            name="nt", fsync=safe.os.fsync, replace=safe.os.replace, open=reject_directory_open
        ),
    )
    path = tmp_path / "state.json"
    safe.atomic_write(path, {"complete": True})
    assert json.loads(path.read_text()) == {"complete": True}

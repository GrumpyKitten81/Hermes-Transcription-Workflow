"""Primitives for conservative, verifiable Termux backups.

These helpers are deliberately independent of the existing watcher entry points.
A caller must serialize a complete workflow with ``watch_lock``.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import subprocess
import tempfile
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.infrastructure.state import FileLock


class SourceChangedError(RuntimeError):
    """The recording changed while it was being examined."""


class StateError(RuntimeError):
    """The persistent state cannot be trusted."""


def add_delete_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--delete-original-after-verified-backup", action="store_true")
    parser.add_argument("--keep-original", action="store_true")


def deletion_enabled(
    *,
    delete: bool = False,
    keep: bool = False,
    env: str | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> bool:
    if keep:
        return False
    if env is None:
        env = settings.get("AUDIOANALYSIS_DELETE_ORIGINAL_AFTER_VERIFIED_BACKUP", "")
    return delete or env.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class FileIdentity:
    size: int
    mtime_ns: int
    device: int
    inode: int
    sha256: str


def _stat(path: Path) -> tuple[int, int, int, int]:
    s = path.stat()
    return s.st_size, s.st_mtime_ns, s.st_dev, s.st_ino


def fingerprint(path: Path, algorithm: str = "sha256") -> tuple[FileIdentity, str]:
    before = _stat(path)
    sha = hashlib.sha256()
    other = hashlib.new(algorithm)
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            sha.update(chunk)
            other.update(chunk)
    if before != _stat(path):
        raise SourceChangedError(f"Recording changed during hashing: {path}")
    return FileIdentity(*before, sha.hexdigest()), other.hexdigest()


def wait_for_stable_file(
    path: Path, *, stable_seconds: float = 8, timeout: float = 900, poll_seconds: float = 1
) -> None:
    deadline = time.monotonic() + timeout
    previous = None
    stable_since = None
    while True:
        now = time.monotonic()
        current = _stat(path)
        if current != previous:
            previous, stable_since = current, now
        elif stable_since is not None and now - stable_since >= stable_seconds:
            return
        if now >= deadline:
            raise TimeoutError(f"Recording did not stabilize: {path}")
        time.sleep(min(poll_seconds, max(0, deadline - now)))


@contextmanager
def file_lock(path: Path) -> Iterator[None]:
    with FileLock(path, blocking=True):
        yield


@contextmanager
def watch_lock(watch_dir: Path) -> Iterator[None]:
    # Both watcher modes share a lock regardless of their chosen state files.
    directory = watch_dir.resolve()
    with ExitStack() as stack:
        try:
            stack.enter_context(file_lock(directory / ".audioanalysis-watch.lock"))
        except RuntimeError as exc:
            cause = exc.__cause__
            if not isinstance(cause, OSError) or cause.errno not in {
                errno.ENOSYS, errno.EOPNOTSUPP
            }:
                raise
            # Android shared storage can open the file but does not support flock.
            lock_name = hashlib.sha256(os.fsencode(directory)).hexdigest() + ".lock"
            lock_dir = Path.home() / ".local/share/audioanalysis-termux/watch-locks"
            stack.enter_context(file_lock(lock_dir / lock_name))
        yield


def atomic_write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as out:
            name = out.name
            json.dump(data, out, ensure_ascii=False, indent=2)
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
        if os.name != "nt":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        if name is not None:
            Path(name).unlink(missing_ok=True)


class SafeState:
    """Versioned state, updated under a separate stable interprocess lock."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self.data = self._load()

    def _load(self) -> dict:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"version": 2, "processed": {}}
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise StateError(f"Invalid state: {self.path}") from exc
        if not isinstance(raw, dict) or not isinstance(raw.get("processed"), dict):
            raise StateError(f"Invalid state structure: {self.path}")
        return raw

    def update(self, key: str, **fields: object) -> dict:
        with file_lock(self.lock_path):
            data = self._load()
            entry = dict(data["processed"].get(key, {}))
            entry.update(fields)
            data["processed"][key] = entry
            data["version"] = 2
            atomic_write(self.path, data)
            self.data = data
            return entry

    def get(self, key: str) -> dict:
        with file_lock(self.lock_path):
            self.data = self._load()
            return dict(self.data["processed"].get(key, {}))

    def is_processed(self, key: str) -> bool:
        entry = self.get(key)
        return entry.get("processing_status") == "success"


@dataclass(frozen=True)
class Verification:
    status: str
    remote: str
    path: str
    object_id: str | None = None
    size: int | None = None
    hash_algorithm: str | None = None
    hash_value: str | None = None
    checked_at: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class RcloneRemote:
    def __init__(self, remote: str, timeout: float = 120):
        self.remote, self.timeout = remote, timeout

    def _run(self, *args: str) -> bytes:
        return subprocess.run(
            ["rclone", *args],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=self.timeout,
        ).stdout

    def objects(self, path: str) -> list[dict]:
        parent, _, name = path.rpartition("/")
        try:
            listing = json.loads(
                self._run(
                    "lsjson", f"{self.remote}:{parent}", "--files-only", "--hash", "--metadata"
                )
            )
        except subprocess.CalledProcessError as exc:
            stderr = (exc.stderr or b"").decode("utf-8", "replace").lower()
            # rclone exits 3 with "directory not found" for missing parents: that is an
            # empty listing, not a verification failure, so the first upload can proceed.
            if exc.returncode == 3 or "directory not found" in stderr:
                return []
            raise
        if not isinstance(listing, list):
            raise ValueError("Invalid rclone listing")
        return [item for item in listing if item.get("Name") == name]

    def readback_hash(self, path: str) -> str:
        # Stream to a temporary file to bound memory while retaining subprocess timeout.
        with tempfile.TemporaryFile() as output:
            subprocess.run(
                ["rclone", "cat", f"{self.remote}:{path}"],
                check=True,
                stdout=output,
                stderr=subprocess.PIPE,
                timeout=self.timeout,
            )
            output.seek(0)
            digest = hashlib.sha256()
            while chunk := output.read(1024 * 1024):
                digest.update(chunk)
            return digest.hexdigest()

    def upload(self, source: Path, path: str) -> None:
        self._run("copyto", str(source), f"{self.remote}:{path}", "--immutable")


def verify_remote(source: Path, remote: RcloneRemote, path: str) -> Verification:
    def result(status: str, reason: str, **kwargs: object) -> Verification:
        return Verification(status, remote.remote, path, reason=reason, **kwargs)

    try:
        identity, _ = fingerprint(source)
        objects = remote.objects(path)
        if not objects:
            return result("missing", "Remote object does not exist")
        if len(objects) != 1:
            return result("conflict", "Remote path is ambiguous")
        obj = objects[0]
        object_id = obj.get("ID")
        size = obj.get("Size")
        if not isinstance(object_id, str) or not object_id or type(size) is not int or size < 0:
            return result("unverified", "Missing object identity or size")
        evidence = {"object_id": object_id, "size": size}
        if size != identity.size:
            return result("conflict", "Remote size differs", **evidence)
        hashes = obj.get("Hashes") or {}
        if not isinstance(hashes, dict):
            return result("unverified", "Invalid remote hashes", **evidence)
        compatible = {"sha256": "sha256", "sha-256": "sha256", "md5": "md5", "sha1": "sha1"}
        usable = [
            (compatible[k.lower()], v)
            for k, v in hashes.items()
            if isinstance(k, str) and k.lower() in compatible and isinstance(v, str) and v
        ]
        algo = "sha256"
        value = identity.sha256
        for algorithm, remote_hash in usable:
            current, local_hash = fingerprint(source, algorithm)
            if current != identity:
                raise SourceChangedError("Recording changed during verification")
            if local_hash.lower() != remote_hash.lower():
                return result("conflict", "Remote checksum differs", **evidence)
            algo, value = algorithm, local_hash
        if not usable:
            if remote.readback_hash(path) != identity.sha256:
                return result("conflict", "Remote content differs", **evidence)
        after = remote.objects(path)
        if len(after) != 1 or after[0] != obj:
            return result("unverified", "Remote changed during verification", **evidence)
        if fingerprint(source)[0] != identity:
            raise SourceChangedError("Recording changed during verification")
        return result(
            "verified",
            "Content verified",
            **evidence,
            hash_algorithm=algo,
            hash_value=value,
            checked_at=datetime.now(timezone.utc).isoformat(),
        )
    except (OSError, ValueError, TypeError, subprocess.SubprocessError, SourceChangedError) as exc:
        return result("unverified", str(exc))


def ensure_remote_copy(source: Path, remote: RcloneRemote, path: str) -> Verification:
    before = verify_remote(source, remote, path)
    if before.status != "missing":
        return before
    try:
        identity, _ = fingerprint(source)
        remote.upload(source, path)
        if fingerprint(source)[0] != identity:
            return Verification(
                "unverified", remote.remote, path, reason="Source changed during upload"
            )
    except subprocess.TimeoutExpired:
        # The transfer may have completed despite a lost response.
        try:
            if fingerprint(source)[0] != identity:
                raise SourceChangedError("Source changed during upload")
        except (OSError, SourceChangedError) as exc:
            return Verification("unverified", remote.remote, path, reason=str(exc))
    except (OSError, ValueError, subprocess.SubprocessError, SourceChangedError) as exc:
        return Verification("unverified", remote.remote, path, reason=str(exc))
    return verify_remote(source, remote, path)


def finish_verified_backup(
    source: Path,
    state: SafeState,
    key: str,
    remote: RcloneRemote,
    path: str,
    *,
    delete: bool = False,
) -> Verification:
    """Persist proof and successful processing before optionally removing a source.

    Call under the watch lock, after the caller has durably recorded processing success.
    A pending deletion is reverified on every invocation.
    """
    entry = state.get(key)
    if entry.get("processing_status") != "success":
        return Verification("unverified", remote.remote, path, reason="Processing incomplete")
    if not source.exists():
        if entry.get("deletion_status") == "pending":
            state.update(key, deletion_status="deleted")
        return Verification("unverified", remote.remote, path, reason="Source missing")
    try:
        identity, _ = fingerprint(source)
        if entry.get("processing_identity") != asdict(identity):
            raise SourceChangedError("Processing status does not identify this recording")
        if entry.get("deletion_status") == "pending" and entry.get("source_identity") != asdict(
            identity
        ):
            raise SourceChangedError("Recording changed since deletion was requested")
        verification = verify_remote(source, remote, path)
        if verification.status != "verified":
            state.update(
                key,
                backup_status=verification.status,
                verification=verification.to_dict(),
                deletion_status="retained",
            )
            return verification
        state.update(
            key,
            backup_status="verified",
            verification=verification.to_dict(),
            source_identity=asdict(identity),
            deletion_status="pending" if delete else "retained",
        )
        if delete:
            if fingerprint(source)[0] != identity:
                raise SourceChangedError("Recording changed before deletion")
            source.unlink()
            state.update(key, deletion_status="deleted")
        return verification
    except (OSError, SourceChangedError) as exc:
        return Verification("unverified", remote.remote, path, reason=str(exc))

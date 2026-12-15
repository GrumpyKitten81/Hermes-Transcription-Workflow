"""Serialize model requests across threads, executors and independent job processes."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from urllib.parse import urlsplit

from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.infrastructure.state import FileLock


def model_lock_path(
    base_url: str, model: str, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> Path:
    """Use endpoint/model identity, independent of profile slot names or output folders."""
    url = urlsplit(base_url)
    host = (url.hostname or "").lower()
    if host in {"localhost", "::1"}:
        host = "127.0.0.1"
    identity = [
        url.scheme.lower(),
        host,
        url.port or (443 if url.scheme == "https" else 80),
        url.path.rstrip("/"),
        model,
    ]
    key = hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()
    default = (
        Path(settings.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
        if os.name == "nt"
        else Path(settings.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    )
    root = Path(settings.get("AUDIOANALYSIS_LOCK_DIR", default / "audioanalysis/model-locks"))
    return root.expanduser().resolve() / f"{key}.lock"


class ModelRequestLock:
    """Thread semaphore plus an optional OS lock released automatically on process death."""

    def __init__(self, max_parallel: int = 1, *, path: Path | None = None) -> None:
        self._semaphore = threading.Semaphore(max_parallel)
        self._path = path
        self._state = threading.local()

    def acquire(self) -> None:
        self._semaphore.acquire()
        try:
            if self._path is not None:
                lock = FileLock(self._path, blocking=True)
                lock.__enter__()
                self._state.lock = lock
        except BaseException:
            self._semaphore.release()
            raise

    def release(self) -> None:
        try:
            lock = getattr(self._state, "lock", None)
            if lock is not None:
                lock.__exit__(None, None, None)
                del self._state.lock
        finally:
            self._semaphore.release()

    def __enter__(self) -> ModelRequestLock:
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()

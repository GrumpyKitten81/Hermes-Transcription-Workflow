"""Process stable recordings in an explicitly configured mounted source folder."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from audioanalysis.application.batch import run_batch
from audioanalysis.application.delivery import deliver_runs
from audioanalysis.config.workflow import read_config, resolve_config
from audioanalysis.core.ports import DEFAULT_SERVICES, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def inbox_config(path, *, settings: RuntimeSettings = DEFAULT_SETTINGS):
    data, base = read_config(path)
    section = data.get("inbox", {})
    if not isinstance(section, dict):
        raise ValueError("inbox must be an object")
    unknown = set(section) - {"source", "state_dir", "start_date", "stable_seconds"}
    if unknown:
        raise ValueError(f"Unknown inbox settings: {sorted(unknown)}")
    for key in ("source", "start_date"):
        if not section.get(key):
            raise ValueError(f"inbox.{key} must be configured explicitly")
    source = (base / Path(section["source"]).expanduser()).resolve()
    start = datetime.fromisoformat(section["start_date"]).astimezone().timestamp()
    stable = float(section.get("stable_seconds", 60))
    if not 0 <= stable < float("inf"):
        raise ValueError("stable_seconds must be finite and nonnegative")
    config = resolve_config(SimpleNamespace(config=str(Path(path).resolve())), settings=settings)
    state_dir = base / Path(section.get("state_dir", str(config.output_dir / ".inbox")))
    state_dir = state_dir.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Mounted inbox source unavailable: {source}")
    return config, source, state_dir, start, stable


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_inbox(
    path: Path,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
):
    config, source, directory, start, stable = inbox_config(path, settings=settings)
    state_file = directory / "state.json"
    summary = {"status": "completed", "processed": [], "pending": [], "errors": []}
    with services.storage.file_lock(directory / ".inbox.lock"):
        state = (
            json.loads(state_file.read_text(encoding="utf-8"))
            if state_file.exists()
            else {"version": 1, "files": {}}
        )
        for audio in sorted(source.rglob("*")):
            if not audio.is_file() or audio.suffix.lower() not in services.storage.audio_extensions:
                continue
            audio = audio.resolve()
            if any(
                root == audio or root in audio.parents
                for root in (config.output_dir, directory, config.archive_dir)
                if root is not None
            ):
                continue
            key = str(audio)
            try:
                before = audio.stat()
                if before.st_mtime < start:
                    continue
                signature = [before.st_size, before.st_mtime_ns]
                entry = state["files"].get(key, {})
                if entry.get("signature") != signature:
                    entry.update(signature=signature, observed=time.time())
                    state["files"][key] = entry
                    services.storage.write_json(state_file, state)
                if (
                    time.time() - entry["observed"] < stable
                    or time.time() - before.st_mtime < stable
                ):
                    summary["pending"].append(key)
                    continue
                content = fingerprint(audio)
                if entry.get("confirmed") == content:
                    continue
                file_config = replace(
                    config,
                    output_dir=config.output_dir
                    / "recordings"
                    / hashlib.sha256(key.encode()).hexdigest()[:24],
                )
                if entry.get("content") == content and entry.get("runs"):
                    deliver_runs(
                        [Path(p) for p in entry["runs"]],
                        file_config,
                        uuid.uuid4().hex,
                        services=services,
                    )
                    result = {"status": "completed"}
                else:
                    result = run_batch([audio], file_config, settings=settings, services=services)
                    entry["content"] = content
                    entry["runs"] = [f["run_dir"] for f in result["files"] if f["status"] == "ok"]
                    services.storage.write_json(state_file, state)
                after = audio.stat()
                if [after.st_size, after.st_mtime_ns] != signature or fingerprint(audio) != content:
                    raise RuntimeError("Recording changed during processing; retained for retry")
                if result["status"] != "completed":
                    raise RuntimeError("Processing or delivery incomplete; retained for retry")
                entry.update(confirmed=content, confirmed_at=time.time())
                summary["processed"].append(key)
                services.storage.write_json(state_file, state)
            except Exception as exc:
                summary["errors"].append({"source": key, "error": str(exc)})
                summary["status"] = "partial"
                services.storage.write_json(state_file, state)
        services.storage.write_json(directory / "last_run.json", summary)
    return summary

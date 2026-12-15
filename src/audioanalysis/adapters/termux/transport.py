"""Shared Termux watcher and verified backup primitives."""

from __future__ import annotations

import hashlib
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator

from audioanalysis.adapters.termux import backup as safe
from audioanalysis.config.environment import redact_secrets
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

AUDIO_EXTENSIONS = {".m4a", ".mp3", ".wav", ".ogg", ".opus", ".flac", ".aac"}
DEFAULT_WATCH_DIR = Path.home() / "storage/shared/Recordings/Voice Recorder"
DEFAULT_OUTPUT_DIR = Path.home() / "audioanalysis-output"
HEARTBEAT_SECONDS = 300
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BACKOFF_SECONDS = 30
DEFAULT_RCLONE_TRANSFER_TIMEOUT = 900


def get_file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.md5(source.read(1024 * 1024)).hexdigest()[:8]


class RecordingDurationError(RuntimeError):
    """Raised when a recording is outside the allowed duration window."""


class MailDeliveryError(RuntimeError):
    """Raised when analysis completed but the success mail could not be sent."""


_ANALYSIS_ERROR_NAMES = frozenset(
    {
        "LanguageDetectionError",
        "LocalTranscriptionError",
        "OpenAIRestError",
        "TranscriptQualityError",
        "TranscriptRejectedError",
    }
)


def _is_domain_error(exc: Exception) -> bool:
    if isinstance(
        exc,
        (MailDeliveryError, RecordingDurationError, RcloneError, TimeoutError, FileNotFoundError),
    ):
        return True
    # Name-based check avoids importing analysis modules (and their heavy extras)
    # in upload-only deployments.
    return (
        type(exc).__module__.startswith("audioanalysis.")
        and type(exc).__name__ in _ANALYSIS_ERROR_NAMES
    )


def classify_workflow_error(exc: Exception) -> tuple[str, str]:
    in_package = type(exc).__module__.startswith("audioanalysis.")
    exc_name = type(exc).__name__ if in_package else ""
    if isinstance(exc, MailDeliveryError):
        return "Mail delivery failed", "Mail delivery failed"
    if isinstance(exc, RecordingDurationError):
        return "Recording duration rejected", "Recording duration rejected"
    if exc_name == "LanguageDetectionError":
        return "Language detection failed", "Language detection failed"
    if exc_name == "TranscriptRejectedError":
        return "Transcription rejected", "Transcription rejected"
    if exc_name == "TranscriptQualityError":
        return "Transcription quality failed", "Transcription quality failed"
    if exc_name == "LocalTranscriptionError":
        return "Local transcription failed", "Local transcription failed"
    if isinstance(exc, RcloneError):
        return "Drive timeout", "Drive timeout"
    if isinstance(exc, TimeoutError):
        return "Network timeout", "Network timeout"
    if exc_name == "OpenAIRestError":
        message = str(exc).lower()
        if "timed out" in message or "timeout" in message:
            return "Network timeout", "Network timeout"
        return "OpenAI API error", "OpenAI API error"
    if isinstance(exc, RuntimeError):
        message = str(exc).lower()
        if "rclone" in message and "timed out" in message:
            return "Drive timeout", "Drive timeout"
        return "Workflow error", "Workflow error"
    if isinstance(exc, FileNotFoundError):
        return "Workflow error", "Audio file not found"
    return "Unexpected error", "Unexpected error"


def _traceback_for_report(exc: Exception) -> str | None:
    if _is_domain_error(exc) or exc.__traceback__ is None:
        return None
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))


def is_retryable_workflow_error(exc: Exception) -> bool:
    return isinstance(exc, (RcloneError, TimeoutError, subprocess.TimeoutExpired))


class RcloneError(RuntimeError):
    """Raised when an rclone subprocess fails or times out."""


@dataclass
class RunLogEntry:
    timestamp: str
    level: str
    step: str
    message: str


@dataclass
class WorkflowRunLog:
    audio_path: Path
    base_name: str
    output_dir: Path
    started_at: datetime = field(default_factory=datetime.now)
    failed_at: datetime | None = None
    duration_seconds: float | None = None
    drive_folder: str | None = None
    audio_backed_up: bool = False
    attempt: int = 0
    max_attempts: int = 1
    entries: list[RunLogEntry] = field(default_factory=list)

    @property
    def log_path(self) -> Path:
        return self.output_dir / "run.log"

    @property
    def rclone_log_path(self) -> Path:
        return self.output_dir / "rclone.log"

    def record(self, level: str, step: str, message: str) -> None:
        self.entries.append(
            RunLogEntry(
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                level=level,
                step=step,
                message=redact_secrets(message, settings=self.settings),
            )
        )
        self._persist()

    def record_exception(self, step: str, exc: Exception) -> None:
        self.record("error", step, f"{type(exc).__name__}: {exc}")
        if not _is_domain_error(exc) and exc.__traceback__ is not None:
            tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            self.record("error", step, f"Traceback:\n{tb.rstrip()}")

    def _persist(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        lines = [self._format_entry(entry) for entry in self.entries]
        self.log_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def _format_entry(self, entry: RunLogEntry) -> str:
        return f"{entry.timestamp} [{entry.level}] {entry.step}: {entry.message}"

    def _last_error_step(self) -> str | None:
        for entry in reversed(self.entries):
            if entry.level == "error":
                return entry.step
        return None

    def summary_lines(self, exc: Exception) -> list[str]:
        category, _short_reason = classify_workflow_error(exc)
        failed_step = self._last_error_step()
        lines = [
            f"Category: {category}",
            f"Failed step: {failed_step or 'unknown'}",
        ]
        if self.max_attempts > 1:
            lines.append(f"Attempts: {self.attempt + 1}/{self.max_attempts}")
        if self.duration_seconds is not None:
            lines.append(f"Duration: {self.duration_seconds:.1f}s")
        if self.drive_folder:
            lines.append(f"Drive folder: {self.drive_folder}")
        elif self.audio_backed_up:
            lines.append("Drive: backed up")
        else:
            lines.append("Drive: not backed up")
        return lines

    def render_error_report(self, exc: Exception) -> str:
        category, _short_reason = classify_workflow_error(exc)
        failed_step = self._last_error_step()
        failed_at = self.failed_at or datetime.now()
        lines = [
            "# Audio Workflow Error",
            "",
            f"- Audio: `{self.audio_path}`",
            f"- Base name: `{self.base_name}`",
        ]
        if self.duration_seconds is not None:
            lines.append(f"- Duration: {self.duration_seconds:.1f}s")
        lines.extend(
            [
                f"- Started at: {self.started_at.strftime('%Y-%m-%d %H:%M:%S')}",
                f"- Failed at: {failed_at.strftime('%Y-%m-%d %H:%M:%S')}",
                f"- Category: {category}",
            ]
        )
        if failed_step:
            attempt_info = ""
            if self.max_attempts > 1:
                attempt_info = f" (attempt {self.attempt + 1}/{self.max_attempts})"
            lines.append(f"- Failed step: {failed_step}{attempt_info}")
        lines.append(f"- Error: `{type(exc).__name__}: {exc}`")
        if self.drive_folder:
            lines.append(f"- Google Drive: `{self.drive_folder}`")
        elif self.audio_backed_up:
            lines.append("- Google Drive: backup completed")
        else:
            lines.append("- Google Drive: backup failed or not verified")
        lines.extend(["", "## Run timeline", ""])
        lines.extend(self._format_entry(entry) for entry in self.entries)
        tb = _traceback_for_report(exc)
        if tb:
            lines.extend(["", "## Traceback", "", tb.rstrip()])
        return redact_secrets("\n".join(lines) + "\n", settings=self.settings)

    settings: RuntimeSettings = field(default=DEFAULT_SETTINGS, repr=False, compare=False)


@dataclass(frozen=True)
class FileSignature:
    path: str
    size: int
    mtime_ns: int
    hash: str

    @property
    def key(self) -> str:
        return f"{self.path}|{self.size}|{self.mtime_ns}|{self.hash}"


class Notifier:
    _run_log_local = threading.local()

    def __init__(
        self,
        use_android_notifications: bool = False,
        *,
        settings: RuntimeSettings = DEFAULT_SETTINGS,
    ):
        self.settings = settings
        self.use_android_notifications = use_android_notifications
        self._android_disabled = False
        self._timeout = float(self.settings.get("TERMUX_NOTIFICATION_TIMEOUT", "5"))

    @classmethod
    @contextmanager
    def bind_run_log(cls, run_log: WorkflowRunLog | None) -> Iterator[None]:
        previous = getattr(cls._run_log_local, "run_log", None)
        cls._run_log_local.run_log = run_log
        try:
            yield
        finally:
            cls._run_log_local.run_log = previous

    def notify(self, title: str, message: str) -> None:
        run_log = getattr(self._run_log_local, "run_log", None)
        if run_log is not None:
            run_log.record("info", title, message)
        if (
            self.use_android_notifications
            and not self._android_disabled
            and self._android_notify(title, message)
        ):
            return
        print(f"[{title}] {message}", flush=True)

    def _android_notify(self, title: str, message: str) -> bool:
        if not shutil.which("termux-notification"):
            self._android_disabled = True
            return False

        try:
            result = subprocess.run(
                [
                    "termux-notification",
                    "--title",
                    title,
                    "--content",
                    message,
                    "--id",
                    "1001",
                ],
                check=False,
                timeout=self._timeout,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            self._android_disabled = True
            return False
        except subprocess.TimeoutExpired:
            self._android_disabled = True
            print(
                "[Hermes-Transcription-Workflow] termux-notification timed out "
                f"after {self._timeout}s; "
                "using console output. Install termux-api (pkg install termux-api) "
                "and grant notification permission if you want Android notifications.",
                file=sys.stderr,
                flush=True,
            )
            return False

        return result.returncode == 0


class ProcessedState(safe.SafeState):
    def __init__(self, path: Path, delete_original: bool = False):
        super().__init__(path)
        self.delete_original = delete_original

    def is_processed(self, signature: FileSignature) -> bool:
        return super().is_processed(signature.key)

    def mark(self, signature: FileSignature, status: str, metadata: dict) -> None:
        self.update(signature.key, status=status, processing_status=status, **metadata)


def secure_backup(
    path: Path,
    signature: FileSignature,
    state: ProcessedState,
    base_name: str,
    notifier: Notifier,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> tuple[str, safe.RcloneRemote, str]:
    remote_name = settings.get("GDRIVE_REMOTE", "gdrive")
    base_dir = settings.get("GDRIVE_BASE_DIR", "AudioWorkflow")
    folder = drive_target_folder(base_name, remote_name, base_dir)
    target = folder.split(":", 1)[1] + f"/{base_name}{path.suffix.lower()}"
    remote = safe.RcloneRemote(
        remote_name, timeout=_rclone_transfer_timeout(settings=settings) or 900
    )
    identity = asdict(safe.fingerprint(path)[0])
    state.update(
        signature.key,
        backup_status="pending",
        source_identity=identity,
        remote=remote_name,
        remote_path=target,
    )
    result = safe.ensure_remote_copy(path, remote, target)
    state.update(signature.key, backup_status=result.status, verification=result.to_dict())
    if result.status != "verified":
        raise RcloneError(f"Remote verification {result.status}: {result.reason}")
    return folder, remote, target


def finish_backup(
    path: Path,
    signature: FileSignature,
    state: ProcessedState,
    remote: safe.RcloneRemote,
    target: str,
) -> None:
    result = safe.finish_verified_backup(
        path, state, signature.key, remote, target, delete=state.delete_original
    )
    if result.status != "verified":
        raise RcloneError(f"Remote verification {result.status}: {result.reason}")


def is_supported_audio(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS


def sanitize_stem(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    return cleaned or "audio"


def timestamped_base_name(path: Path, now: datetime | None = None) -> str:
    try:
        stat = path.stat()
        timestamp = datetime.fromtimestamp(stat.st_mtime)
    except FileNotFoundError:
        timestamp = now or datetime.now()
    return f"{timestamp.strftime('%Y%m%d_%H%M%S')}_{sanitize_stem(path.stem)}"


def file_signature(path: Path) -> FileSignature:
    stat = path.stat()
    return FileSignature(
        path=str(path.resolve()),
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        hash=get_file_hash(path),
    )


def wait_for_stable_file(
    path: Path,
    stable_seconds: float = 8.0,
    poll_seconds: float = 1.0,
    timeout_seconds: float | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> None:
    if timeout_seconds is None:
        timeout_seconds = float(settings.get("FILE_STABLE_TIMEOUT_SECONDS", "900"))
    deadline = time.monotonic() + timeout_seconds
    stable_since: float | None = None
    last_state: tuple[int, int, int, int] | None = None

    while True:
        stat = path.stat()
        state = (stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino)
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError(f"Timed out waiting for a stable recording: {path}")

        if state == last_state:
            stable_since = stable_since or now
            if now - stable_since >= stable_seconds:
                return
        else:
            last_state = state
            stable_since = None

        time.sleep(poll_seconds)


def drive_target_folder(base_name: str, remote: str, base_dir: str) -> str:
    date_part = base_name[:8]
    year = date_part[:4]
    month = date_part[4:6]
    day = date_part[6:8]
    return f"{remote}:{base_dir}/{year}/{month}/{day}/{base_name}"


def _resolve_rclone_timeout(
    env_name: str, default: int, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> float | None:
    if env_name in settings:
        value = float(settings[env_name])
        return None if value <= 0 else value
    legacy = settings.get("RCLONE_TIMEOUT")
    if legacy is not None:
        value = float(legacy)
        return None if value <= 0 else value
    return float(default)


def _rclone_transfer_timeout(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float | None:
    return _resolve_rclone_timeout(
        "RCLONE_TRANSFER_TIMEOUT", DEFAULT_RCLONE_TRANSFER_TIMEOUT, settings=settings
    )


def resolve_max_retries(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    return int(settings.get("TERMUX_MAX_RETRIES", str(DEFAULT_MAX_RETRIES)))


def resolve_retry_backoff_seconds(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float:
    return float(settings.get("TERMUX_RETRY_BACKOFF_SECONDS", str(DEFAULT_RETRY_BACKOFF_SECONDS)))


class AudioCreatedHandler:
    def __init__(self, pending: queue.Queue[Path]):
        self.pending = pending

    def on_created(self, event) -> None:
        if not event.is_directory:
            path = Path(event.src_path)
            if is_supported_audio(path):
                self.pending.put(path)

    def on_modified(self, event) -> None:
        if not event.is_directory:
            path = Path(event.src_path)
            if is_supported_audio(path):
                self.pending.put(path)


def worker_loop(
    pending: queue.Queue[Path],
    state: ProcessedState,
    notifier: Notifier,
    process_fn: Callable[[Path, ProcessedState, Notifier], None],
) -> None:
    queued: set[Path] = set()
    while True:
        path = pending.get()
        try:
            if path in queued:
                continue
            queued.add(path)
            if path.exists() and is_supported_audio(path):
                try:
                    process_fn(path, state, notifier)
                except Exception as exc:  # noqa: BLE001
                    notifier.notify("Workflow error", f"{path.name}: {exc}")
        finally:
            queued.discard(path)
            pending.task_done()


def run_watchdog(
    *,
    watch_dir: Path,
    state: ProcessedState,
    notifier: Notifier,
    process_fn: Callable[[Path, ProcessedState, Notifier], None],
    scan_existing: bool = False,
    app_name: str = "Hermes-Transcription-Workflow",
) -> int:
    try:
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer
    except ImportError:
        print("Error: watchdog is required. Install it with pip install watchdog.", file=sys.stderr)
        return 1

    pending: queue.Queue[Path] = queue.Queue()
    worker = threading.Thread(
        target=worker_loop,
        args=(pending, state, notifier, process_fn),
        daemon=True,
    )
    worker.start()

    if scan_existing:
        for path in sorted(watch_dir.iterdir()):
            if is_supported_audio(path):
                pending.put(path)

    class Handler(AudioCreatedHandler, FileSystemEventHandler):
        pass

    observer = Observer()
    observer.schedule(Handler(pending), str(watch_dir), recursive=False)
    observer.start()
    notifier.notify(app_name, f"Watching: {watch_dir}")

    last_heartbeat = 0.0
    try:
        while True:
            now = time.monotonic()
            if now - last_heartbeat >= HEARTBEAT_SECONDS:
                notifier.notify(f"{app_name} alive", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                last_heartbeat = now
            time.sleep(2)
    except KeyboardInterrupt:
        observer.stop()
        notifier.notify(app_name, "Stopped")

    observer.join()
    return 0

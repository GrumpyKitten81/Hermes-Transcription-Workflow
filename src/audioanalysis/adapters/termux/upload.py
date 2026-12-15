"""
Termux upload-only watchdog: watch audio folder, upload to Drive, remove local files.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

from audioanalysis.adapters.termux import backup as safe
from audioanalysis.adapters.termux.transport import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_WATCH_DIR,
    Notifier,
    ProcessedState,
    WorkflowRunLog,
    file_signature,
    finish_backup,
    is_retryable_workflow_error,
    resolve_max_retries,
    resolve_retry_backoff_seconds,
    run_watchdog,
    secure_backup,
    timestamped_base_name,
    wait_for_stable_file,
)
from audioanalysis.config.environment import require_drive_destination
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

DEFAULT_UPLOAD_STATE_PATH = Path.home() / ".audioanalysis_termux_upload_state.json"
APP_NAME = "AudioUpload"


def _handle_upload_failure(
    path: Path,
    signature,
    state: ProcessedState,
    output_dir: Path,
    base_name: str,
    exc: Exception,
    notifier: Notifier,
    run_log: WorkflowRunLog,
    drive_folder: str | None,
    audio_backed_up: bool,
    *,
    rclone_log_path: Path | None = None,
) -> None:
    run_log.record_exception("upload", exc)
    notifier.notify("Upload error", f"{path.name}: {exc}")

    if not state.is_processed(signature):
        state.mark(signature, "failed", {"base_name": base_name, "error": str(exc)})


def process_upload_file(
    path: Path,
    state: ProcessedState,
    notifier: Notifier,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> None:
    with safe.watch_lock(path.parent):
        _process_upload_file_locked(path, state, notifier, settings=settings)


def _process_upload_file_locked(
    path: Path,
    state: ProcessedState,
    notifier: Notifier,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> None:
    wait_for_stable_file(
        path,
        stable_seconds=float(settings.get("FILE_STABLE_SECONDS", "8")),
        poll_seconds=float(settings.get("FILE_POLL_SECONDS", "1")),
        settings=settings,
    )

    signature = file_signature(path)
    if state.is_processed(signature):
        entry = state.get(signature.key)
        if entry.get("remote") and entry.get("remote_path"):
            finish_backup(
                path, signature, state, safe.RcloneRemote(entry["remote"]), entry["remote_path"]
            )
        notifier.notify(APP_NAME, f"Already processed: {path.name}")
        return

    base_name = timestamped_base_name(path)
    output_root = Path(settings.get("TERMUX_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)).expanduser()
    output_dir = output_root / base_name
    output_dir.mkdir(parents=True, exist_ok=True)
    run_log = WorkflowRunLog(
        audio_path=path, base_name=base_name, output_dir=output_dir, settings=settings
    )
    rclone_log_path = run_log.rclone_log_path
    drive_folder: str | None = None
    audio_backed_up = False
    max_retries = resolve_max_retries(settings=settings)
    backoff_seconds = resolve_retry_backoff_seconds(settings=settings)
    run_log.max_attempts = max_retries + 1
    last_exc: Exception | None = None

    with Notifier.bind_run_log(run_log):
        run_log.record("info", "stable_file", f"File stable: {path.name}")
        try:
            for attempt in range(max_retries + 1):
                run_log.attempt = attempt
                if attempt > 0:
                    notifier.notify(
                        APP_NAME,
                        f"Retrying for {path.name} ({attempt}/{max_retries})",
                    )
                    run_log.record(
                        "warning",
                        "retry",
                        f"Retry attempt {attempt}/{max_retries}",
                    )
                    time.sleep(backoff_seconds)
                try:
                    if not audio_backed_up:
                        drive_folder, remote, target = secure_backup(
                            path, signature, state, base_name, notifier, settings=settings
                        )
                        audio_backed_up = True
                    identity = asdict(safe.fingerprint(path)[0])
                    if identity != state.get(signature.key).get("source_identity"):
                        raise safe.SourceChangedError("Recording changed during processing")
                    state.update(
                        signature.key,
                        processing_status="success",
                        status="success",
                        processing_identity=identity,
                        base_name=base_name,
                        upload_only=True,
                    )
                    finish_backup(path, signature, state, remote, target)
                    run_log.record("info", "upload", f"Completed successfully: {path.name}")
                    notifier.notify(APP_NAME, f"Done: {path.name}")
                    return
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if is_retryable_workflow_error(exc) and attempt < max_retries:
                        run_log.record_exception("upload", exc)
                        run_log.record(
                            "warning",
                            "retry",
                            f"Retry scheduled after {type(exc).__name__}: {exc}",
                        )
                        continue
                    raise
        except Exception as exc:  # noqa: BLE001
            failure_exc = last_exc or exc
            _handle_upload_failure(
                path=path,
                signature=signature,
                state=state,
                output_dir=output_dir,
                base_name=base_name,
                exc=failure_exc,
                notifier=notifier,
                run_log=run_log,
                drive_folder=drive_folder,
                audio_backed_up=audio_backed_up,
                rclone_log_path=rclone_log_path,
            )


def parse_args(
    argv: list[str] | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Watch Termux voice recordings and upload them to Google Drive.",
    )
    parser.add_argument(
        "--watch-dir",
        default=settings.get("AUDIO_WATCH_DIR", str(DEFAULT_WATCH_DIR)),
    )
    parser.add_argument(
        "--state-path",
        default=settings.get("TERMUX_UPLOAD_STATE_PATH", str(DEFAULT_UPLOAD_STATE_PATH)),
    )
    parser.add_argument("--android-notifications", action="store_true")
    parser.add_argument("--scan-existing", action="store_true")
    safe.add_delete_arguments(parser)
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS, services=None
) -> int:
    args = parse_args(argv, settings=settings)

    try:
        require_drive_destination(settings=settings)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if not shutil.which("rclone"):
        print("Error: rclone is required on PATH.", file=sys.stderr)
        return 1

    watch_dir = Path(args.watch_dir).expanduser()
    watch_dir.mkdir(parents=True, exist_ok=True)
    state = ProcessedState(
        Path(args.state_path).expanduser(),
        safe.deletion_enabled(
            delete=args.delete_original_after_verified_backup,
            keep=args.keep_original,
            settings=settings,
        ),
    )
    notifier = Notifier(args.android_notifications, settings=settings)

    return run_watchdog(
        watch_dir=watch_dir,
        state=state,
        notifier=notifier,
        process_fn=partial(process_upload_file, settings=settings),
        scan_existing=args.scan_existing,
        app_name=APP_NAME,
    )

"""
Termux watchdog workflow for audio recordings.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Iterable

from audioanalysis.config.environment import (
    redact_secrets,
    require_drive_destination,
)
from audioanalysis.core.ports import DEFAULT_SERVICES, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

try:
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer
except ImportError:  # pragma: no cover - reported cleanly by main()
    FileSystemEventHandler = object
    Observer = None

from audioanalysis.adapters.asr.language import detect_language
from audioanalysis.adapters.asr.transcription import transcribe_audio
from audioanalysis.adapters.asr.whisper_cpp import LocalTranscriptionError
from audioanalysis.adapters.storage.identity import create_transcript_id
from audioanalysis.adapters.storage.layout import RunOutputLayout
from audioanalysis.adapters.storage.transcripts import save_transcription
from audioanalysis.adapters.termux import backup as safe
from audioanalysis.adapters.termux.mailer import send_mail
from audioanalysis.adapters.termux.transport import (
    FileSignature,
    MailDeliveryError,
    Notifier,
    ProcessedState,
    RcloneError,
    RecordingDurationError,
    WorkflowRunLog,
    _rclone_transfer_timeout,
    _resolve_rclone_timeout,
    classify_workflow_error,
    drive_target_folder,
    file_signature,
    finish_backup,
    resolve_max_retries,
    resolve_retry_backoff_seconds,
    run_watchdog,
    secure_backup,
    timestamped_base_name,
    wait_for_stable_file,
)
from audioanalysis.core.audio import resolve_transcription_backend
from audioanalysis.core.detected_language import LanguageDetectionError
from audioanalysis.core.transcript import TranscriptQualityError
from audioanalysis.infrastructure.ffmpeg import configure_ffmpeg, probe_audio_duration_seconds
from audioanalysis.infrastructure.http import OpenAIRestError
from audioanalysis.processing.preprocessing import preprocess_transcript
from audioanalysis.processing.reports import run_reports

AUDIO_EXTENSIONS = {".m4a", ".mp3", ".wav", ".ogg", ".opus", ".flac", ".aac"}
DEFAULT_WATCH_DIR = Path.home() / "storage/shared/Recordings/Voice Recorder"
DEFAULT_OUTPUT_DIR = Path.home() / "audioanalysis-output"
DEFAULT_STATE_PATH = Path.home() / ".audioanalysis_termux_state.json"
HEARTBEAT_SECONDS = 300
DEFAULT_MIN_DURATION_SECONDS = 60
DEFAULT_MAX_DURATION_SECONDS = 10800
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BACKOFF_SECONDS = 30
DEFAULT_RCLONE_TRANSFER_TIMEOUT = 900
DEFAULT_RCLONE_LIST_TIMEOUT = 120


def ensure_api_key(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> str:
    """Return the API key or exit with a helpful message."""
    api_key = settings.get("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable not set.")
        print("Set it via environment variable or a .env file before running.")
        sys.exit(1)
    return api_key


def transcript_from_json(json_path: Path) -> str:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    return str(data.get("combined_text", "")).strip()


def _rclone_list_timeout(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float | None:
    return _resolve_rclone_timeout(
        "RCLONE_LIST_TIMEOUT", DEFAULT_RCLONE_LIST_TIMEOUT, settings=settings
    )


def _run_subprocess(
    command: list[str],
    timeout: float | None,
    timeout_label: str,
    *,
    capture_output: bool = False,
) -> subprocess.CompletedProcess:
    kwargs: dict = {"check": True, "timeout": timeout}
    if capture_output:
        kwargs["capture_output"] = True
        kwargs["text"] = True
    try:
        return subprocess.run(command, **kwargs)
    except subprocess.TimeoutExpired as exc:
        seconds = int(timeout) if timeout is not None else 0
        raise RcloneError(f"rclone timed out after {seconds}s ({timeout_label})") from exc
    except subprocess.CalledProcessError as exc:
        raise RcloneError(f"rclone failed with exit code {exc.returncode}") from exc


def run_rclone(
    args: list[str], log_path: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> None:
    command = ["rclone", *args]
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command.extend(["--log-file", str(log_path), "--log-level", "INFO"])
    timeout = _rclone_transfer_timeout(settings=settings)
    _run_subprocess(command, timeout=timeout, timeout_label="transfer")


def resolve_rclone_log_path(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> Path | None:
    log_path_value = settings.get("RCLONE_LOG_PATH", str(Path.home() / "logs/rclone-gdrive.log"))
    return Path(log_path_value).expanduser() if log_path_value else None


def rclone_list_files(
    remote_folder: str,
    log_path: Path | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> list[str]:
    command = ["rclone", "lsf", remote_folder, "--files-only"]
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command.extend(["--log-file", str(log_path), "--log-level", "INFO"])
    timeout = _rclone_list_timeout(settings=settings)
    result = _run_subprocess(command, timeout=timeout, timeout_label="list", capture_output=True)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def verify_uploaded_audio(
    target_folder: str,
    uploaded_file_name: str,
    log_path: Path | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> bool:
    return uploaded_file_name in rclone_list_files(
        target_folder, log_path=log_path, settings=settings
    )


def try_verify_uploaded_audio(
    drive_folder: str,
    uploaded_file_name: str,
    notifier: Notifier,
    log_path: Path | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> bool:
    try:
        if verify_uploaded_audio(
            drive_folder, uploaded_file_name, log_path=log_path, settings=settings
        ):
            return True
        notifier.notify(
            "Hermes-Transcription-Workflow",
            f"Drive verify warning: {uploaded_file_name} not found in {drive_folder}",
        )
        return False
    except RcloneError as exc:
        notifier.notify("Hermes-Transcription-Workflow", f"Drive verify warning: {exc}")
        return False
    except Exception as exc:  # noqa: BLE001
        notifier.notify("Hermes-Transcription-Workflow", f"Drive verify warning: {exc}")
        return False


def upload_audio_to_drive(
    audio_path: Path,
    base_name: str,
    *,
    rclone_log_path: Path | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> str:
    remote = settings.get("GDRIVE_REMOTE", "gdrive")
    base_dir = settings.get("GDRIVE_BASE_DIR", "AudioWorkflow")
    log_path = (
        rclone_log_path
        if rclone_log_path is not None
        else resolve_rclone_log_path(settings=settings)
    )
    target_folder = drive_target_folder(base_name, remote, base_dir)

    run_rclone(
        [
            "copyto",
            str(audio_path),
            f"{target_folder}/{base_name}{audio_path.suffix.lower()}",
        ],
        log_path=log_path,
        settings=settings,
    )
    return target_folder


def upload_artifacts_to_drive(
    drive_folder: str,
    artifacts: Iterable[Path],
    *,
    rclone_log_path: Path | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> None:
    log_path = (
        rclone_log_path
        if rclone_log_path is not None
        else resolve_rclone_log_path(settings=settings)
    )
    for artifact in artifacts:
        if artifact.is_file():
            run_rclone(["copy", str(artifact), drive_folder], log_path=log_path, settings=settings)


def upload_to_drive(
    audio_path: Path,
    base_name: str,
    artifacts: Iterable[Path],
    *,
    rclone_log_path: Path | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> str:
    target_folder = upload_audio_to_drive(
        audio_path, base_name, rclone_log_path=rclone_log_path, settings=settings
    )
    upload_artifacts_to_drive(
        target_folder, artifacts, rclone_log_path=rclone_log_path, settings=settings
    )
    return target_folder


def resolve_min_duration_seconds(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float:
    return float(settings.get("TERMUX_MIN_DURATION_SECONDS", str(DEFAULT_MIN_DURATION_SECONDS)))


def resolve_max_duration_seconds(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float:
    return float(settings.get("TERMUX_MAX_DURATION_SECONDS", str(DEFAULT_MAX_DURATION_SECONDS)))


def validate_recording_duration(
    duration_seconds: float, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> None:
    min_duration = resolve_min_duration_seconds(settings=settings)
    max_duration = resolve_max_duration_seconds(settings=settings)
    if duration_seconds < min_duration:
        raise RecordingDurationError(
            f"Recording duration {duration_seconds:.1f}s is below minimum "
            f"{min_duration:.0f}s ({min_duration / 60:.1f} min)."
        )
    if duration_seconds > max_duration:
        raise RecordingDurationError(
            f"Recording duration {duration_seconds:.1f}s exceeds maximum "
            f"{max_duration:.0f}s ({max_duration / 3600:.1f} h)."
        )


def backup_audio_to_drive(
    audio_path: Path,
    base_name: str,
    notifier: Notifier,
    *,
    rclone_log_path: Path | None = None,
    run_log: WorkflowRunLog | None = None,
    notify_title: str = "Hermes-Transcription-Workflow",
    continue_message: str = "Continuing analysis; audio upload reported success by rclone",
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> str:
    notifier.notify(notify_title, f"Uploading to Drive: {audio_path.name}")
    drive_folder = upload_audio_to_drive(
        audio_path, base_name, rclone_log_path=rclone_log_path, settings=settings
    )
    if run_log is not None:
        run_log.drive_folder = drive_folder
        run_log.record("info", "backup", f"Upload completed: {drive_folder}")
    uploaded_file_name = f"{base_name}{audio_path.suffix.lower()}"
    log_path = (
        rclone_log_path
        if rclone_log_path is not None
        else resolve_rclone_log_path(settings=settings)
    )
    if not try_verify_uploaded_audio(
        drive_folder, uploaded_file_name, notifier, log_path=log_path, settings=settings
    ):
        if run_log is not None:
            run_log.record("warning", "backup", f"Verify warning: {uploaded_file_name} not found")
        raise RcloneError(f"Remote verification failed: {uploaded_file_name}")
    elif run_log is not None:
        run_log.audio_backed_up = True
        run_log.record("info", "backup", f"Verify ok: {uploaded_file_name}")
    return drive_folder


def backup_to_drive(
    audio_path: Path,
    base_name: str,
    artifacts: Iterable[Path],
    notifier: Notifier,
    *,
    rclone_log_path: Path | None = None,
    run_log: WorkflowRunLog | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> str:
    drive_folder = backup_audio_to_drive(
        audio_path,
        base_name,
        notifier,
        rclone_log_path=rclone_log_path,
        run_log=run_log,
        settings=settings,
    )
    upload_artifacts_to_drive(
        drive_folder, artifacts, rclone_log_path=rclone_log_path, settings=settings
    )
    return drive_folder


def is_transient_workflow_error(exc: Exception) -> bool:
    if isinstance(exc, RcloneError):
        return True
    if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
        return True
    if isinstance(exc, RuntimeError):
        message = str(exc).lower()
        return "rclone" in message and "timed out" in message
    if isinstance(exc, OpenAIRestError):
        if isinstance(exc.__cause__, OSError):
            return True
        message = str(exc).lower()
        return "timed out" in message or "timeout" in message
    return False


def is_retryable_workflow_error(exc: Exception) -> bool:
    if isinstance(
        exc,
        (
            RecordingDurationError,
            LanguageDetectionError,
            TranscriptQualityError,
            LocalTranscriptionError,
            MailDeliveryError,
        ),
    ):
        return False
    return is_transient_workflow_error(exc)


def remove_local_audio_after_backup(audio_path: Path, notifier: Notifier) -> None:
    # Deletion is deliberately disabled until a persistent integrity proof exists.
    notifier.notify("Hermes-Transcription-Workflow", f"Original retained: {audio_path.name}")


def build_success_mail_body(
    audio_path: Path,
    language: str,
    drive_folder: str,
    transcript_path: Path,
    cleaned_transcript_path: Path,
    context_label: str,
    language_source: str,
    transcription_backend: str,
    transcription_model: str,
    report_paths: list[Path],
) -> str:
    reports = "\n".join(f"- {path.name}" for path in report_paths)
    fallback_note = ""
    if language_source == "fallback_default":
        fallback_note = "Language fallback: DE (automatic detection failed)\n"
    model_line = ""
    if transcription_model:
        model_line = f"Transcription model: {transcription_model}\n"
    return (
        "Audio workflow completed.\n\n"
        f"Audio: {audio_path}\n"
        f"Detected language: {language}\n"
        f"Transcription backend: {transcription_backend}\n"
        f"{model_line}"
        f"{fallback_note}"
        f"Transcript context: {context_label}\n"
        f"Original transcript: {transcript_path.name}\n"
        f"Cleaned transcript: {cleaned_transcript_path.name}\n"
        f"Google Drive: {drive_folder}\n\n"
        f"Attached original transcript: {transcript_path.name}\n"
        f"Attached cleaned transcript: {cleaned_transcript_path.name}\n"
        "Attached Markdown reports:\n"
        f"{reports}\n"
    )


def write_error_report(
    output_dir: Path,
    base_name: str,
    error: Exception,
    run_log: WorkflowRunLog,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{base_name}_error.md"
    run_log.failed_at = datetime.now()
    path.write_text(run_log.render_error_report(error), encoding="utf-8")
    return path


def _rclone_log_for_mail(
    output_dir: Path, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> Path | None:
    rclone_log = output_dir / "rclone.log"
    if not rclone_log.is_file() or rclone_log.stat().st_size == 0:
        return None

    contents = rclone_log.read_text(encoding="utf-8", errors="replace")
    sanitized = redact_secrets(contents, settings=settings)
    if sanitized != contents:
        rclone_log = output_dir / "rclone_mail.log"
        rclone_log.write_text(sanitized, encoding="utf-8")

    max_lines_value = settings.get("TERMUX_RUN_LOG_RCLONE_MAX_LINES")
    if not max_lines_value:
        return rclone_log

    max_lines = int(max_lines_value)
    if max_lines <= 0:
        return rclone_log

    lines = rclone_log.read_text(encoding="utf-8").splitlines()
    if len(lines) <= max_lines:
        return rclone_log

    truncated = output_dir / "rclone_mail.log"
    truncated.write_text("\n".join(lines[-max_lines:]) + "\n", encoding="utf-8")
    return truncated


def collect_partial_artifacts(
    output_dir: Path, *, for_mail: bool = False, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> list[Path]:
    if not output_dir.exists():
        return []

    artifacts: list[Path] = []
    seen: set[str] = set()

    def add(path: Path) -> None:
        key = str(path.resolve())
        if path.is_file() and key not in seen:
            seen.add(key)
            artifacts.append(path)

    for path in sorted(output_dir.glob("*_error.md")):
        add(path)

    add(output_dir / "run.log")

    if for_mail:
        rclone_log = _rclone_log_for_mail(output_dir, settings=settings)
    else:
        rclone_log = output_dir / "rclone.log"
        if not rclone_log.is_file() or rclone_log.stat().st_size == 0:
            rclone_log = None
    if rclone_log is not None:
        add(rclone_log)

    for name in (
        "transcript.txt",
        "transcript.json",
        "transcript_bereinigt.txt",
        "analysis.md",
        "requirements.json",
        "meta.json",
    ):
        add(output_dir / name)

    for path in sorted(output_dir.glob("*_transcript.txt")):
        add(path)
    for path in sorted(output_dir.glob("*_transcript_bereinigt.txt")):
        add(path)
    for path in sorted(output_dir.glob("*_detailed.json")):
        add(path)

    reports_dir = output_dir / "reports"
    if reports_dir.is_dir():
        for path in sorted(reports_dir.glob("*.md")):
            add(path)

    return artifacts


def build_error_mail_body(
    audio_path: Path,
    base_name: str,
    exc: Exception,
    error_report_path: Path,
    partial_artifacts: list[Path],
    run_log: WorkflowRunLog,
    drive_folder: str | None = None,
) -> str:
    category, _short_reason = classify_workflow_error(exc)
    summary = "\n".join(f"- {line}" for line in run_log.summary_lines(exc))
    attachment_names = [
        path.name for path in partial_artifacts if path.name != error_report_path.name
    ]
    attachment_lines = "\n".join(f"- {name}" for name in attachment_names) or "- none"
    drive_line = (
        f"Google Drive: {drive_folder}\n\n"
        if drive_folder
        else "Google Drive: backup failed or not verified; local audio preserved for retry.\n\n"
    )
    if isinstance(exc, MailDeliveryError):
        return (
            "Audio analysis completed, but the success mail could not be delivered.\n\n"
            f"Audio: {audio_path}\n"
            f"Base name: {base_name}\n"
            f"Category: {category}\n"
            f"Error: {type(exc).__name__}: {exc}\n\n"
            f"{summary}\n\n"
            f"Attached logs: {error_report_path.name}"
            + (f", {', '.join(attachment_names)}" if attachment_names else "")
            + "\n\n"
            f"{drive_line}"
        )
    return (
        "Audio workflow failed.\n\n"
        f"Audio: {audio_path}\n"
        f"Base name: {base_name}\n"
        f"Category: {category}\n"
        f"Error: {type(exc).__name__}: {exc}\n\n"
        f"{summary}\n\n"
        f"Error report: {error_report_path.name}\n"
        "Attached files:\n"
        f"{attachment_lines}\n\n"
        f"{drive_line}"
    )


def send_workflow_error_mail(
    audio_path: Path,
    base_name: str,
    exc: Exception,
    error_report_path: Path,
    attachment_paths: list[Path],
    notifier: Notifier,
    run_log: WorkflowRunLog,
    drive_folder: str | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> None:
    if send_mail is None:
        notifier.notify(
            "Hermes-Transcription-Workflow",
            "Error mail skipped: Termux mailer could not be imported.",
        )
        return

    _category, short_reason = classify_workflow_error(exc)
    subject = f"Hermes-Transcription-Workflow ERROR {base_name} — {short_reason}"
    body = build_error_mail_body(
        audio_path=audio_path,
        base_name=base_name,
        exc=exc,
        error_report_path=error_report_path,
        partial_artifacts=attachment_paths,
        run_log=run_log,
        drive_folder=drive_folder,
    )

    try:
        notifier.notify("Hermes-Transcription-Workflow", f"Sending error mail: {audio_path.name}")
        send_mail(
            subject=redact_secrets(subject, settings=settings),
            body=redact_secrets(body, settings=settings),
            attachment_paths=attachment_paths,
            settings=settings,
        )
    except Exception as mail_exc:  # noqa: BLE001
        run_log.record_exception("failure_recovery", mail_exc)
        notifier.notify(
            "Workflow error",
            f"Failed to send error mail for {audio_path.name}: {mail_exc}",
        )


def _run_analysis_workflow(
    path: Path,
    output_dir: Path,
    base_name: str,
    drive_folder: str,
    notifier: Notifier,
    *,
    rclone_log_path: Path | None = None,
    run_log: WorkflowRunLog | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> str:
    api_key = ensure_api_key(settings=settings)
    transcription_backend = resolve_transcription_backend(settings=settings)
    if run_log is not None:
        run_log.record(
            "info", "transcribe", f"Using transcription backend: {transcription_backend}"
        )

    notifier.notify("Hermes-Transcription-Workflow", f"Detecting language: {path.name}")
    detection = detect_language(
        audio_path=path,
        output_dir=output_dir,
        api_key=api_key,
        sample_seconds=int(settings.get("LANGUAGE_SAMPLE_SECONDS", "45")),
        min_confidence=float(settings.get("LANGUAGE_MIN_CONFIDENCE", "0.6")),
        settings=settings,
    )
    if run_log is not None:
        if detection.source == "fallback_default":
            run_log.record(
                "info",
                "language",
                f"Language fallback to {detection.language} (source={detection.source})",
            )
        else:
            run_log.record(
                "info",
                "language",
                (
                    f"Detected {detection.language} "
                    f"(source={detection.source}, confidence={detection.confidence})"
                ),
            )

    notifier.notify(
        "Hermes-Transcription-Workflow", f"Transcribing {path.name} as {detection.language}"
    )
    layout = RunOutputLayout.for_run_dir(
        output_dir, language=detection.language, recording_id=base_name
    )
    transcriptions = transcribe_audio(
        audio_path=path,
        language=detection.language,
        output_dir=layout.cache_dir,
        start_time=None,
        end_time=None,
        api_key=api_key,
        layout=layout,
        settings=settings,
    )
    saved = save_transcription(
        transcriptions, path, detection.language, output_dir, layout=layout, settings=settings
    )
    transcript_id, tid_path = create_transcript_id(
        path,
        saved["timestamp"],
        run_dir=layout.run_dir,
        name_hint=base_name,
    )
    transcript_path = Path(saved["text_path"])
    json_path = Path(saved["json_path"])
    transcript = transcript_from_json(json_path)
    transcription_details = json.loads(json_path.read_text(encoding="utf-8"))
    transcription_model = str(
        transcription_details.get("whisper_model")
        or transcription_details.get("asr_model")
        or transcription_details.get("model")
        or ""
    )
    if run_log is not None:
        run_log.record("info", "transcribe", "Transcription saved")

    notifier.notify("Hermes-Transcription-Workflow", f"Preprocessing transcript: {path.name}")
    preprocessed = preprocess_transcript(
        transcript=transcript,
        language=detection.language,
        output_dir=output_dir,
        transcript_path=transcript_path,
        json_path=json_path,
        api_key=api_key,
        settings=settings,
        services=services,
    )
    cleaned_transcript_path = preprocessed.cleaned_path
    if run_log is not None:
        run_log.record(
            "info",
            "preprocess",
            f"Context={preprocessed.context_id} ({preprocessed.context_label})",
        )

    metadata = {
        "audio_path": str(path),
        "base_name": base_name,
        "recording_timestamp": base_name[:15],
        "transcript_id": transcript_id,
        "language": detection.language,
        "language_source": detection.source,
        "language_confidence": detection.confidence,
        "transcription_backend": transcription_backend,
        "transcription_model": transcription_model,
        "context_id": preprocessed.context_id,
        "context_label": preprocessed.context_label,
    }
    reports = run_reports(
        transcript=preprocessed.cleaned_text,
        language=detection.language,
        metadata=metadata,
        output_dir=output_dir / "reports",
        api_key=api_key,
        settings=settings,
        services=services,
    )
    report_paths = [report.path for report in reports]
    if run_log is not None:
        run_log.record("info", "reports", f"Generated {len(report_paths)} report(s)")

    notifier.notify("Hermes-Transcription-Workflow", f"Uploading artifacts to Drive: {path.name}")
    upload_artifacts_to_drive(
        drive_folder,
        [transcript_path, cleaned_transcript_path, json_path, tid_path, *report_paths],
        rclone_log_path=rclone_log_path,
        settings=settings,
    )
    if run_log is not None:
        run_log.record("info", "artifacts_upload", "Artifacts uploaded to Drive")

    if send_mail is None:
        raise RuntimeError("Termux mailer could not be imported.")

    notifier.notify("Hermes-Transcription-Workflow", f"Sending mail: {path.name}")
    try:
        send_mail(
            subject=f"Hermes-Transcription-Workflow {base_name} ({detection.language})",
            body=build_success_mail_body(
                audio_path=path,
                language=detection.language,
                drive_folder=drive_folder,
                transcript_path=transcript_path,
                cleaned_transcript_path=cleaned_transcript_path,
                context_label=preprocessed.context_label,
                language_source=detection.source,
                transcription_backend=transcription_backend,
                transcription_model=transcription_model,
                report_paths=report_paths,
            ),
            attachment_paths=[transcript_path, cleaned_transcript_path, *report_paths],
            settings=settings,
        )
    except Exception as mail_exc:  # noqa: BLE001
        if run_log is not None:
            run_log.record_exception("mail", mail_exc)
        raise MailDeliveryError(str(mail_exc)) from mail_exc

    if run_log is not None:
        run_log.record("info", "mail", "Success mail sent")
    return detection.language


def _handle_workflow_failure(
    path: Path,
    signature: FileSignature,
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
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> None:
    run_log.record_exception("workflow", exc)
    error_report = write_error_report(output_dir, base_name, exc, run_log)
    attachments = collect_partial_artifacts(output_dir, for_mail=True, settings=settings)
    resolved_drive_folder = drive_folder

    send_workflow_error_mail(
        audio_path=path,
        base_name=base_name,
        exc=exc,
        error_report_path=error_report,
        attachment_paths=attachments,
        notifier=notifier,
        run_log=run_log,
        drive_folder=resolved_drive_folder,
        settings=settings,
    )
    if not state.is_processed(signature):
        state.mark(signature, "failed", {"base_name": base_name, "error_report": str(error_report)})
    if isinstance(exc, LanguageDetectionError):
        title = "Language error"
    elif isinstance(exc, TranscriptQualityError):
        title = "Transcription error"
    elif isinstance(exc, RecordingDurationError):
        title = "Duration error"
    elif isinstance(exc, MailDeliveryError):
        title = "Mail error"
    else:
        title = "Workflow error"
    notifier.notify(title, f"{path.name}: {exc}")


def process_audio_file(
    path: Path,
    state: ProcessedState,
    notifier: Notifier,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> None:
    with safe.watch_lock(path.parent):
        _process_audio_file_locked(path, state, notifier, settings=settings, services=services)


def _process_audio_file_locked(
    path: Path,
    state: ProcessedState,
    notifier: Notifier,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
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
        notifier.notify("Hermes-Transcription-Workflow", f"Already processed: {path.name}")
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
            duration = probe_audio_duration_seconds(path, settings=settings)
            run_log.duration_seconds = duration
            min_duration = resolve_min_duration_seconds(settings=settings)
            max_duration = resolve_max_duration_seconds(settings=settings)
            run_log.record(
                "info",
                "validate_duration",
                f"Duration {duration:.1f}s (allowed {min_duration:.0f}s-{max_duration:.0f}s)",
            )
            validate_recording_duration(duration, settings=settings)

            for attempt in range(max_retries + 1):
                run_log.attempt = attempt
                if attempt > 0:
                    notifier.notify(
                        "Hermes-Transcription-Workflow",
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
                        run_log.audio_backed_up = True
                        audio_backed_up = True
                    language = _run_analysis_workflow(
                        path,
                        output_dir,
                        base_name,
                        drive_folder,
                        notifier,
                        rclone_log_path=rclone_log_path,
                        run_log=run_log,
                        settings=settings,
                        services=services,
                    )
                    identity = asdict(safe.fingerprint(path)[0])
                    if identity != state.get(signature.key).get("source_identity"):
                        raise safe.SourceChangedError("Recording changed during processing")
                    state.update(
                        signature.key,
                        processing_status="success",
                        status="success",
                        processing_identity=identity,
                        base_name=base_name,
                        language=language,
                    )
                    finish_backup(path, signature, state, remote, target)
                    run_log.record("info", "workflow", f"Completed successfully: {path.name}")
                    notifier.notify("Hermes-Transcription-Workflow", f"Done: {path.name}")
                    return
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if is_retryable_workflow_error(exc) and attempt < max_retries:
                        run_log.record_exception("workflow", exc)
                        run_log.record(
                            "warning",
                            "retry",
                            f"Retry scheduled after {type(exc).__name__}: {exc}",
                        )
                        continue
                    raise
        except Exception as exc:  # noqa: BLE001
            failure_exc = last_exc or exc
            _handle_workflow_failure(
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
                settings=settings,
            )


def parse_args(
    argv: list[str] | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch Termux voice recordings.")
    parser.add_argument(
        "--watch-dir",
        default=settings.get("AUDIO_WATCH_DIR", str(DEFAULT_WATCH_DIR)),
    )
    parser.add_argument(
        "--state-path",
        default=settings.get("TERMUX_STATE_PATH", str(DEFAULT_STATE_PATH)),
    )
    parser.add_argument("--android-notifications", action="store_true")
    parser.add_argument("--scan-existing", action="store_true")
    safe.add_delete_arguments(parser)
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS, services=None
) -> int:
    if services is None:
        from audioanalysis.bootstrap import build_services

        services = build_services()
    args = parse_args(argv, settings=settings)

    try:
        require_drive_destination(settings=settings)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if not shutil.which("rclone"):
        print("Error: rclone is required on PATH.", file=sys.stderr)
        return 1

    ffmpeg_dir = configure_ffmpeg(settings.get("FFMPEG_PATH"))
    if not ffmpeg_dir and not shutil.which("ffmpeg"):
        print("Error: ffmpeg is required on PATH or via FFMPEG_PATH.", file=sys.stderr)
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
        process_fn=partial(process_audio_file, settings=settings, services=services),
        scan_existing=args.scan_existing,
    )

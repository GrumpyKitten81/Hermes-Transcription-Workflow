import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from audioanalysis.adapters.asr.whisper_cpp import LocalTranscriptionError
from audioanalysis.adapters.termux import analysis as termux_watch
from audioanalysis.adapters.termux.analysis import (
    FileSignature,
    ProcessedState,
    RcloneError,
    RecordingDurationError,
    WorkflowRunLog,
    build_success_mail_body,
    classify_workflow_error,
    collect_partial_artifacts,
    drive_target_folder,
    process_audio_file,
    timestamped_base_name,
    upload_to_drive,
    validate_recording_duration,
    verify_uploaded_audio,
)
from audioanalysis.adapters.termux.transport import is_supported_audio, sanitize_stem
from audioanalysis.bootstrap import build_services
from audioanalysis.config.environment import capture_settings
from audioanalysis.core.detected_language import LanguageDetectionError
from audioanalysis.core.transcript import TranscriptQualityError
from audioanalysis.infrastructure.http import OpenAIRestError


def _fake_save_transcription(
    _transcriptions, _path, _language, output_dir, *, layout, settings=None, services=None
):
    output_dir.mkdir(parents=True, exist_ok=True)
    transcript = output_dir / "transcript.txt"
    transcript.write_text("hello", encoding="utf-8")
    json_path = output_dir / "transcript.json"
    json_path.write_text('{"combined_text":"hello"}', encoding="utf-8")
    return {
        "text_path": str(transcript),
        "json_path": str(json_path),
        "timestamp": "20260516_123045",
    }


def _fake_preprocess_transcript(**kwargs):
    transcript_path = Path(kwargs["transcript_path"])
    transcript = kwargs["transcript"]
    cleaned_path = transcript_path.with_name(
        f"{transcript_path.stem}_bereinigt{transcript_path.suffix}"
    )
    cleaned_text = f"cleaned: {transcript}"
    cleaned_path.write_text(cleaned_text, encoding="utf-8")
    return SimpleNamespace(
        original_text=transcript,
        cleaned_text=cleaned_text,
        cleaned_path=cleaned_path,
        context_id="privat",
        context_label="Privat – persönliche oder geschäftliche Abstimmung",
    )


def _mock_successful_preprocess(monkeypatch, *, settings=None, services=None) -> None:
    monkeypatch.setattr(termux_watch, "preprocess_transcript", _fake_preprocess_transcript)


def _mock_valid_duration(
    monkeypatch, seconds: float = 120.0, *, settings=None, services=None
) -> None:
    monkeypatch.setattr(
        termux_watch,
        "probe_audio_duration_seconds",
        lambda _path, *, settings=None, services=None: seconds,
    )


def _mock_successful_drive_backup(
    monkeypatch, on_upload=None, *, settings=None, services=None
) -> None:
    import hashlib

    class Remote:
        remote = "drive"
        content = None

        def __init__(self, *args, **kwargs):
            pass

        def objects(self, path, *, settings=None, services=None):
            if self.content is None:
                return []
            return [
                {
                    "Name": path.rsplit("/", 1)[-1],
                    "ID": "1",
                    "Size": len(self.content),
                    "Hashes": {"SHA-256": hashlib.sha256(self.content).hexdigest()},
                }
            ]

        def upload(self, path, target, *, settings=None, services=None):
            self.content = path.read_bytes()
            if on_upload:
                on_upload()

    remote = Remote()
    monkeypatch.setattr(termux_watch.safe, "RcloneRemote", lambda *a, **k: remote)
    monkeypatch.setattr(termux_watch, "upload_artifacts_to_drive", lambda *a, **k: None)


def test_notifier_falls_back_when_termux_notification_times_out(monkeypatch, capsys):
    notifier = termux_watch.Notifier(use_android_notifications=True)

    def hang(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd="termux-notification", timeout=notifier._timeout)

    monkeypatch.setattr(
        termux_watch.shutil,
        "which",
        lambda name, *, settings=None, services=None: "/bin/termux-notification",
    )
    monkeypatch.setattr(termux_watch.subprocess, "run", hang)

    notifier.notify("AudioAnalysis", "Watching: /tmp")

    captured = capsys.readouterr()
    assert "[AudioAnalysis] Watching: /tmp" in captured.out
    assert "timed out" in captured.err
    assert notifier._android_disabled


def test_audio_extension_filter(tmp_path):
    audio = tmp_path / "recording.M4A"
    audio.write_bytes(b"audio")
    text = tmp_path / "note.txt"
    text.write_text("no", encoding="utf-8")

    assert is_supported_audio(audio)
    assert not is_supported_audio(text)


def test_timestamped_base_name_uses_file_mtime_and_sanitized_stem(tmp_path):
    path = tmp_path / "Voice Note (1).m4a"
    path.write_bytes(b"audio")
    timestamp = datetime(2026, 5, 16, 12, 30, 45).timestamp()
    os.utime(path, (timestamp, timestamp))

    assert timestamped_base_name(path) == "20260516_123045_Voice_Note_1"
    assert sanitize_stem(" !!! ") == "audio"


def test_processed_state_marks_and_reads_signature(tmp_path):
    state_path = tmp_path / "state.json"
    state = ProcessedState(state_path)
    signature = FileSignature(path="/tmp/a.m4a", size=10, mtime_ns=20, hash="abcd")

    assert not state.is_processed(signature)
    state.mark(signature, "success", {"language": "DE"})

    reloaded = ProcessedState(state_path)
    assert reloaded.is_processed(signature)
    data = json.loads(state_path.read_text(encoding="utf-8"))
    assert data["processed"][signature.key]["language"] == "DE"


def test_drive_target_folder_groups_by_date():
    assert drive_target_folder("20260516_123045_note", "gdrive", "AudioWorkflow") == (
        "gdrive:AudioWorkflow/2026/05/16/20260516_123045_note"
    )


def test_workflow_run_log_persists_and_renders_error_report(tmp_path):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    output_dir = tmp_path / "output"
    run_log = WorkflowRunLog(
        audio_path=audio, base_name="20260101_120000_note", output_dir=output_dir
    )
    run_log.duration_seconds = 120.0
    run_log.record("info", "backup", "Upload completed")
    run_log.record("error", "language", "LanguageDetectionError: confidence too low")

    assert (output_dir / "run.log").exists()
    assert "backup" in (output_dir / "run.log").read_text(encoding="utf-8")

    exc = LanguageDetectionError("confidence too low")
    report = run_log.render_error_report(exc)
    assert "# Audio Workflow Error" in report
    assert "Duration: 120.0s" in report
    assert "Failed step: language" in report
    assert "Run timeline" in report
    assert run_log.summary_lines(exc)[0].startswith("Category:")


def test_collect_partial_artifacts_orders_logs_and_truncates_rclone_for_mail(tmp_path, monkeypatch):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "20260101_note_error.md").write_text("# error", encoding="utf-8")
    (output_dir / "run.log").write_text("run", encoding="utf-8")
    (output_dir / "transcript.txt").write_text("hello", encoding="utf-8")
    rclone_log = output_dir / "rclone.log"
    rclone_log.write_text("\n".join(f"line-{index}" for index in range(150)), encoding="utf-8")

    artifacts = collect_partial_artifacts(output_dir, for_mail=True, settings=capture_settings())
    assert [path.name for path in artifacts[:3]] == [
        "20260101_note_error.md",
        "run.log",
        "rclone.log",
    ]

    monkeypatch.setenv("TERMUX_RUN_LOG_RCLONE_MAX_LINES", "20")
    mail_artifacts = collect_partial_artifacts(
        output_dir, for_mail=True, settings=capture_settings()
    )
    rclone_attachment = next(path for path in mail_artifacts if path.name.startswith("rclone"))
    assert rclone_attachment.name == "rclone_mail.log"
    assert len(rclone_attachment.read_text(encoding="utf-8").splitlines()) == 20


def test_upload_to_drive_uses_copyto_for_audio_and_copy_for_artifacts(tmp_path, monkeypatch):
    audio = tmp_path / "note.M4A"
    audio.write_bytes(b"audio")
    report = tmp_path / "report.md"
    report.write_text("# Report", encoding="utf-8")
    calls = []

    def fake_run_rclone(args, log_path=None, *, settings=None, services=None):
        calls.append(args)

    monkeypatch.setenv("GDRIVE_REMOTE", "drive")
    monkeypatch.setenv("GDRIVE_BASE_DIR", "Audio")
    monkeypatch.setenv("RCLONE_LOG_PATH", "")
    monkeypatch.setattr(termux_watch, "run_rclone", fake_run_rclone)

    target = upload_to_drive(
        audio, "20260516_123045_note", [report, Path("missing.md")], settings=capture_settings()
    )

    assert target == "drive:Audio/2026/05/16/20260516_123045_note"
    assert calls == [
        [
            "copyto",
            str(audio),
            "drive:Audio/2026/05/16/20260516_123045_note/20260516_123045_note.m4a",
        ],
        ["copy", str(report), "drive:Audio/2026/05/16/20260516_123045_note"],
    ]


def test_verify_uploaded_audio_checks_remote_listing(monkeypatch):
    monkeypatch.setattr(
        termux_watch,
        "rclone_list_files",
        lambda *_args, **_kwargs: ["a.m4a", "b.md"],
    )
    assert verify_uploaded_audio("drive:Audio/path", "a.m4a", settings=capture_settings())
    assert not verify_uploaded_audio("drive:Audio/path", "missing.m4a", settings=capture_settings())


def test_validate_recording_duration_rejects_short_and_long(monkeypatch):
    monkeypatch.setenv("TERMUX_MIN_DURATION_SECONDS", "60")
    monkeypatch.setenv("TERMUX_MAX_DURATION_SECONDS", "10800")

    validate_recording_duration(60, settings=capture_settings())
    validate_recording_duration(10800, settings=capture_settings())

    with pytest.raises(RecordingDurationError, match="below minimum"):
        validate_recording_duration(59.9, settings=capture_settings())

    with pytest.raises(RecordingDurationError, match="exceeds maximum"):
        validate_recording_duration(10800.1, settings=capture_settings())


def test_process_audio_file_deletes_on_verified_upload(tmp_path, monkeypatch):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    state = ProcessedState(tmp_path / "state.json", delete_original=True)
    notifier = termux_watch.Notifier(use_android_notifications=False)

    report_path = tmp_path / "report.md"
    report_path.write_text("# report", encoding="utf-8")
    sent: dict = {"called": False, "attachment_paths": None}

    def capture_send_mail(**kwargs):
        sent["called"] = True
        sent["attachment_paths"] = kwargs.get("attachment_paths")

    monkeypatch.setattr(termux_watch, "wait_for_stable_file", lambda *_args, **_kwargs: None)
    _mock_valid_duration(monkeypatch)
    _mock_successful_drive_backup(monkeypatch)
    monkeypatch.setattr(
        termux_watch, "ensure_api_key", lambda *, settings=None, services=None: "key"
    )
    monkeypatch.setattr(
        termux_watch,
        "detect_language",
        lambda **_kwargs: SimpleNamespace(language="DE", source="test", confidence=1.0),
    )
    monkeypatch.setattr(termux_watch, "transcribe_audio", lambda **_kwargs: [])
    monkeypatch.setattr(termux_watch, "save_transcription", _fake_save_transcription)
    _mock_successful_preprocess(monkeypatch)
    monkeypatch.setattr(
        termux_watch,
        "run_reports",
        lambda **_kwargs: [SimpleNamespace(path=report_path)],
    )
    monkeypatch.setattr(termux_watch, "send_mail", capture_send_mail)
    monkeypatch.setenv("TERMUX_OUTPUT_DIR", str(tmp_path / "output"))

    process_audio_file(
        audio, state, notifier, settings=capture_settings(), services=build_services()
    )

    assert not audio.exists()
    assert sent["called"]
    attachment_paths = sent["attachment_paths"]
    assert attachment_paths is not None
    assert len(attachment_paths) == 3
    assert attachment_paths[0].name == "transcript.txt"
    assert attachment_paths[1].name == "transcript_bereinigt.txt"
    assert attachment_paths[2] == report_path
    stored = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    statuses = [entry["status"] for entry in stored["processed"].values()]
    assert statuses == ["success"]


def test_process_audio_file_continues_when_verify_fails(tmp_path, monkeypatch):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    state = ProcessedState(tmp_path / "state.json", delete_original=True)
    notifier = termux_watch.Notifier(use_android_notifications=False)
    monkeypatch.setattr(termux_watch, "wait_for_stable_file", lambda *a, **k: None)
    _mock_valid_duration(monkeypatch)
    monkeypatch.setattr(termux_watch, "send_mail", lambda **k: None)
    monkeypatch.setenv("TERMUX_MAX_RETRIES", "0")
    monkeypatch.setenv("TERMUX_OUTPUT_DIR", str(tmp_path / "output"))
    result = termux_watch.safe.Verification(
        "unverified", "drive", "audio", reason="verification failed"
    )
    monkeypatch.setattr(
        termux_watch.safe, "ensure_remote_copy", lambda *a, settings=None, services=None: result
    )
    monkeypatch.setattr(
        termux_watch, "_run_analysis_workflow", lambda *a, **k: pytest.fail("analysis ran")
    )
    process_audio_file(
        audio, state, notifier, settings=capture_settings(), services=build_services()
    )
    assert audio.exists()
    entry = next(iter(json.loads(state.path.read_text())["processed"].values()))
    assert entry["status"] == "failed" and entry["backup_status"] == "unverified"
    assert not state.is_processed(termux_watch.file_signature(audio))


def test_process_audio_file_sends_error_mail_on_transcript_quality_failure(tmp_path, monkeypatch):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    state = ProcessedState(tmp_path / "state.json")
    notifier = termux_watch.Notifier(use_android_notifications=False)
    sent: dict = {"called": False, "subject": None, "body": None, "attachment_paths": None}
    uploaded = {"audio_calls": 0, "artifact_calls": 0}

    def capture_send_mail(**kwargs):
        sent["called"] = True
        sent["subject"] = kwargs.get("subject")
        sent["body"] = kwargs.get("body")
        sent["attachment_paths"] = kwargs.get("attachment_paths")

    def track_audio_upload(*_args, **_kwargs):
        uploaded["audio_calls"] += 1
        return "drive:Audio/folder"

    def track_artifact_upload(*_args, **_kwargs):
        uploaded["artifact_calls"] += 1

    def raise_quality_error(**_kwargs):
        raise TranscriptQualityError("Transcript classified as 'Unklar' (unklar).")

    monkeypatch.setattr(termux_watch, "wait_for_stable_file", lambda *_args, **_kwargs: None)
    _mock_valid_duration(monkeypatch)
    _mock_successful_drive_backup(
        monkeypatch, lambda *, settings=None, services=None: track_audio_upload()
    )
    monkeypatch.setattr(termux_watch, "upload_artifacts_to_drive", track_artifact_upload)
    monkeypatch.setattr(termux_watch, "verify_uploaded_audio", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        termux_watch, "ensure_api_key", lambda *, settings=None, services=None: "key"
    )
    monkeypatch.setattr(
        termux_watch,
        "detect_language",
        lambda **_kwargs: SimpleNamespace(language="DE", source="test", confidence=1.0),
    )
    monkeypatch.setattr(termux_watch, "transcribe_audio", lambda **_kwargs: [])
    monkeypatch.setattr(termux_watch, "save_transcription", _fake_save_transcription)
    monkeypatch.setattr(termux_watch, "preprocess_transcript", raise_quality_error)
    monkeypatch.setattr(termux_watch, "send_mail", capture_send_mail)
    monkeypatch.setenv("TERMUX_OUTPUT_DIR", str(tmp_path / "output"))

    process_audio_file(
        audio, state, notifier, settings=capture_settings(), services=build_services()
    )

    assert audio.exists()
    assert uploaded["audio_calls"] == 1
    assert uploaded["artifact_calls"] == 0
    assert sent["called"]
    assert sent["subject"] is not None
    assert "ERROR" in sent["subject"]
    assert "Transcription quality failed" in sent["subject"]
    assert "TranscriptQualityError" in sent["body"]
    attachment_paths = sent["attachment_paths"]
    assert attachment_paths is not None
    assert any(path.name.endswith("_error.md") for path in attachment_paths)
    assert any(path.name == "transcript.txt" for path in attachment_paths)
    stored = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    statuses = [entry["status"] for entry in stored["processed"].values()]
    assert statuses == ["failed"]


def test_process_audio_file_sends_error_mail_on_language_failure(tmp_path, monkeypatch):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    state = ProcessedState(tmp_path / "state.json")
    notifier = termux_watch.Notifier(use_android_notifications=False)
    sent: dict = {"called": False, "subject": None, "body": None, "attachment_paths": None}
    uploaded = {"audio_calls": 0, "artifact_calls": 0}

    def capture_send_mail(**kwargs):
        sent["called"] = True
        sent["subject"] = kwargs.get("subject")
        sent["body"] = kwargs.get("body")
        sent["attachment_paths"] = kwargs.get("attachment_paths")

    def track_audio_upload(*_args, **_kwargs):
        uploaded["audio_calls"] += 1
        return "drive:Audio/folder"

    def track_artifact_upload(*_args, **_kwargs):
        uploaded["artifact_calls"] += 1

    def raise_language_error(**_kwargs):
        raise LanguageDetectionError(
            "Could not detect language as DE, EN, or ES with sufficient confidence."
        )

    monkeypatch.setattr(termux_watch, "wait_for_stable_file", lambda *_args, **_kwargs: None)
    _mock_valid_duration(monkeypatch)
    _mock_successful_drive_backup(
        monkeypatch, lambda *, settings=None, services=None: track_audio_upload()
    )
    monkeypatch.setattr(termux_watch, "upload_artifacts_to_drive", track_artifact_upload)
    monkeypatch.setattr(termux_watch, "verify_uploaded_audio", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        termux_watch, "ensure_api_key", lambda *, settings=None, services=None: "key"
    )
    monkeypatch.setattr(termux_watch, "detect_language", raise_language_error)
    monkeypatch.setattr(termux_watch, "send_mail", capture_send_mail)
    monkeypatch.setenv("TERMUX_OUTPUT_DIR", str(tmp_path / "output"))

    process_audio_file(
        audio, state, notifier, settings=capture_settings(), services=build_services()
    )

    assert audio.exists()
    assert uploaded["audio_calls"] == 1
    assert uploaded["artifact_calls"] == 0
    assert sent["called"]
    assert sent["subject"] is not None
    assert "ERROR" in sent["subject"]
    assert "Language detection failed" in sent["body"]
    assert "Failed step: workflow" in sent["body"]
    assert "gdrive:AudioWorkflow" in sent["body"]
    attachment_paths = sent["attachment_paths"]
    assert attachment_paths is not None
    assert any(path.name.endswith("_error.md") for path in attachment_paths)
    assert any(path.name == "run.log" for path in attachment_paths)
    error_report = next(path for path in attachment_paths if path.name.endswith("_error.md"))
    assert "Run timeline" in error_report.read_text(encoding="utf-8")
    output_dirs = list((tmp_path / "output").iterdir())
    assert len(output_dirs) == 1
    assert (output_dirs[0] / "run.log").exists()
    stored = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    statuses = [entry["status"] for entry in stored["processed"].values()]
    assert statuses == ["failed"]


def test_process_audio_file_sends_error_mail_on_openai_error(tmp_path, monkeypatch):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    state = ProcessedState(tmp_path / "state.json")
    notifier = termux_watch.Notifier(use_android_notifications=False)
    sent: dict = {"called": False, "subject": None, "body": None}
    uploaded = {"audio_calls": 0, "artifact_calls": 0}

    def capture_send_mail(**kwargs):
        sent["called"] = True
        sent["subject"] = kwargs.get("subject")
        sent["body"] = kwargs.get("body")

    def track_audio_upload(*_args, **_kwargs):
        uploaded["audio_calls"] += 1
        return "drive:Audio/folder"

    def track_artifact_upload(*_args, **_kwargs):
        uploaded["artifact_calls"] += 1

    def raise_openai_error(**_kwargs):
        raise OpenAIRestError(
            'OpenAI API request failed with HTTP 429: {"error":{"message":"quota exceeded"}}'
        )

    monkeypatch.setattr(termux_watch, "wait_for_stable_file", lambda *_args, **_kwargs: None)
    _mock_valid_duration(monkeypatch)
    _mock_successful_drive_backup(
        monkeypatch, lambda *, settings=None, services=None: track_audio_upload()
    )
    monkeypatch.setattr(termux_watch, "upload_artifacts_to_drive", track_artifact_upload)
    monkeypatch.setattr(termux_watch, "verify_uploaded_audio", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        termux_watch, "ensure_api_key", lambda *, settings=None, services=None: "key"
    )
    monkeypatch.setattr(
        termux_watch,
        "detect_language",
        lambda **_kwargs: SimpleNamespace(language="DE", source="test", confidence=1.0),
    )
    monkeypatch.setattr(termux_watch, "transcribe_audio", raise_openai_error)
    monkeypatch.setattr(termux_watch, "send_mail", capture_send_mail)
    monkeypatch.setenv("TERMUX_OUTPUT_DIR", str(tmp_path / "output"))

    process_audio_file(
        audio, state, notifier, settings=capture_settings(), services=build_services()
    )

    assert audio.exists()
    assert uploaded["audio_calls"] == 1
    assert uploaded["artifact_calls"] == 0
    assert sent["called"]
    assert sent["subject"] is not None
    assert "ERROR" in sent["subject"]
    assert "OpenAI API error" in sent["subject"]
    assert "quota exceeded" in sent["body"]
    stored = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    statuses = [entry["status"] for entry in stored["processed"].values()]
    assert statuses == ["failed"]


def test_send_error_mail_failure_does_not_raise(tmp_path, monkeypatch, capsys):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    state = ProcessedState(tmp_path / "state.json")
    notifier = termux_watch.Notifier(use_android_notifications=False)

    def raise_language_error(**_kwargs):
        raise LanguageDetectionError("confidence too low")

    def failing_send_mail(**_kwargs):
        raise RuntimeError("SMTP connection failed")

    monkeypatch.setattr(termux_watch, "wait_for_stable_file", lambda *_args, **_kwargs: None)
    _mock_valid_duration(monkeypatch)
    _mock_successful_drive_backup(monkeypatch)
    monkeypatch.setattr(
        termux_watch, "ensure_api_key", lambda *, settings=None, services=None: "key"
    )
    monkeypatch.setattr(termux_watch, "detect_language", raise_language_error)
    monkeypatch.setattr(termux_watch, "send_mail", failing_send_mail)
    monkeypatch.setenv("TERMUX_OUTPUT_DIR", str(tmp_path / "output"))

    process_audio_file(
        audio, state, notifier, settings=capture_settings(), services=build_services()
    )

    captured = capsys.readouterr()
    assert "Failed to send error mail" in captured.out
    stored = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    statuses = [entry["status"] for entry in stored["processed"].values()]
    assert statuses == ["failed"]


def test_process_audio_file_rejects_short_recording_and_backups_to_drive(tmp_path, monkeypatch):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    state = ProcessedState(tmp_path / "state.json")
    notifier = termux_watch.Notifier(use_android_notifications=False)
    sent: dict = {"called": False, "subject": None, "body": None}
    uploaded = {"called": False, "detect_language_called": False}

    def capture_send_mail(**kwargs):
        sent["called"] = True
        sent["subject"] = kwargs.get("subject")
        sent["body"] = kwargs.get("body")

    def track_upload(*_args, **_kwargs):
        uploaded["called"] = True
        return "drive:Audio/folder"

    def fail_if_detect_language(**_kwargs):
        uploaded["detect_language_called"] = True
        raise AssertionError("detect_language should not run for short recordings")

    monkeypatch.setattr(termux_watch, "wait_for_stable_file", lambda *_args, **_kwargs: None)
    _mock_valid_duration(monkeypatch, seconds=30)
    monkeypatch.setattr(termux_watch, "detect_language", fail_if_detect_language)
    monkeypatch.setattr(termux_watch, "upload_audio_to_drive", track_upload)
    monkeypatch.setattr(termux_watch, "upload_artifacts_to_drive", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(termux_watch, "verify_uploaded_audio", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(termux_watch, "send_mail", capture_send_mail)
    monkeypatch.setenv("TERMUX_OUTPUT_DIR", str(tmp_path / "output"))

    process_audio_file(
        audio, state, notifier, settings=capture_settings(), services=build_services()
    )

    assert not uploaded["detect_language_called"]
    assert not uploaded["called"]
    assert audio.exists()
    assert sent["called"]
    assert "Recording duration rejected" in sent["subject"]
    assert "below minimum" in sent["body"]
    stored = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    statuses = [entry["status"] for entry in stored["processed"].values()]
    assert statuses == ["failed"]


def test_process_audio_file_rejects_long_recording_and_backups_to_drive(tmp_path, monkeypatch):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    state = ProcessedState(tmp_path / "state.json")
    notifier = termux_watch.Notifier(use_android_notifications=False)
    sent: dict = {"called": False, "subject": None, "body": None}
    uploaded = {"called": False, "detect_language_called": False}

    def capture_send_mail(**kwargs):
        sent["called"] = True
        sent["subject"] = kwargs.get("subject")
        sent["body"] = kwargs.get("body")

    def track_upload(*_args, **_kwargs):
        uploaded["called"] = True
        return "drive:Audio/folder"

    def fail_if_detect_language(**_kwargs):
        uploaded["detect_language_called"] = True
        raise AssertionError("detect_language should not run for long recordings")

    monkeypatch.setattr(termux_watch, "wait_for_stable_file", lambda *_args, **_kwargs: None)
    _mock_valid_duration(monkeypatch, seconds=12000)
    monkeypatch.setattr(termux_watch, "detect_language", fail_if_detect_language)
    monkeypatch.setattr(termux_watch, "upload_audio_to_drive", track_upload)
    monkeypatch.setattr(termux_watch, "upload_artifacts_to_drive", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(termux_watch, "verify_uploaded_audio", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(termux_watch, "send_mail", capture_send_mail)
    monkeypatch.setenv("TERMUX_OUTPUT_DIR", str(tmp_path / "output"))

    process_audio_file(
        audio, state, notifier, settings=capture_settings(), services=build_services()
    )

    assert not uploaded["detect_language_called"]
    assert not uploaded["called"]
    assert audio.exists()
    assert sent["called"]
    assert "Recording duration rejected" in sent["subject"]
    assert "exceeds maximum" in sent["body"]
    stored = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    statuses = [entry["status"] for entry in stored["processed"].values()]
    assert statuses == ["failed"]


def test_process_audio_file_keeps_local_audio_during_analysis(tmp_path, monkeypatch):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    state = ProcessedState(tmp_path / "state.json", delete_original=True)
    notifier = termux_watch.Notifier(use_android_notifications=False)
    seen = {"exists_during_detect": False}

    def detect_language(**_kwargs):
        seen["exists_during_detect"] = audio.exists()
        return SimpleNamespace(language="DE", source="test", confidence=1.0)

    monkeypatch.setattr(termux_watch, "wait_for_stable_file", lambda *_args, **_kwargs: None)
    _mock_valid_duration(monkeypatch)
    _mock_successful_drive_backup(monkeypatch)
    monkeypatch.setattr(
        termux_watch, "ensure_api_key", lambda *, settings=None, services=None: "key"
    )
    monkeypatch.setattr(termux_watch, "detect_language", detect_language)
    monkeypatch.setattr(termux_watch, "transcribe_audio", lambda **_kwargs: [])
    monkeypatch.setattr(termux_watch, "save_transcription", _fake_save_transcription)
    _mock_successful_preprocess(monkeypatch)
    monkeypatch.setattr(termux_watch, "run_reports", lambda **_kwargs: [])
    monkeypatch.setattr(termux_watch, "send_mail", lambda **_kwargs: None)
    monkeypatch.setenv("TERMUX_OUTPUT_DIR", str(tmp_path / "output"))

    process_audio_file(
        audio, state, notifier, settings=capture_settings(), services=build_services()
    )

    assert seen["exists_during_detect"]
    assert not audio.exists()


def test_process_audio_file_retries_on_transient_timeout(tmp_path, monkeypatch):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    state = ProcessedState(tmp_path / "state.json")
    notifier = termux_watch.Notifier(use_android_notifications=False)
    attempts = {"count": 0}

    def flaky_detect_language(**_kwargs):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise TimeoutError("The read operation timed out")
        return SimpleNamespace(language="DE", source="test", confidence=1.0)

    monkeypatch.setattr(termux_watch, "wait_for_stable_file", lambda *_args, **_kwargs: None)
    _mock_valid_duration(monkeypatch)
    _mock_successful_drive_backup(monkeypatch)
    monkeypatch.setattr(
        termux_watch, "ensure_api_key", lambda *, settings=None, services=None: "key"
    )
    monkeypatch.setattr(termux_watch, "detect_language", flaky_detect_language)
    monkeypatch.setattr(termux_watch, "transcribe_audio", lambda **_kwargs: [])
    monkeypatch.setattr(termux_watch, "save_transcription", _fake_save_transcription)
    _mock_successful_preprocess(monkeypatch)
    monkeypatch.setattr(termux_watch, "run_reports", lambda **_kwargs: [])
    monkeypatch.setattr(termux_watch, "send_mail", lambda **_kwargs: None)
    monkeypatch.setattr(time, "sleep", lambda _seconds, *, settings=None, services=None: None)
    monkeypatch.setenv("TERMUX_MAX_RETRIES", "2")
    monkeypatch.setenv("TERMUX_OUTPUT_DIR", str(tmp_path / "output"))

    process_audio_file(
        audio, state, notifier, settings=capture_settings(), services=build_services()
    )

    assert attempts["count"] == 3
    output_dirs = list((tmp_path / "output").iterdir())
    assert len(output_dirs) == 1
    run_log_text = (output_dirs[0] / "run.log").read_text(encoding="utf-8")
    assert "retry" in run_log_text.lower()
    assert run_log_text.count("Retry scheduled") == 2
    stored = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    statuses = [entry["status"] for entry in stored["processed"].values()]
    assert statuses == ["success"]


def test_process_audio_file_mail_failure_after_success(tmp_path, monkeypatch):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    state = ProcessedState(tmp_path / "state.json")
    notifier = termux_watch.Notifier(use_android_notifications=False)
    sent: dict = {"subject": None, "body": None}
    uploaded = {"audio_calls": 0}

    def capture_send_mail(**kwargs):
        sent["subject"] = kwargs.get("subject")
        sent["body"] = kwargs.get("body")
        raise TimeoutError("The read operation timed out")

    def track_audio_upload(*_args, **_kwargs):
        uploaded["audio_calls"] += 1
        return "drive:Audio/folder"

    monkeypatch.setattr(termux_watch, "wait_for_stable_file", lambda *_args, **_kwargs: None)
    _mock_valid_duration(monkeypatch)
    _mock_successful_drive_backup(
        monkeypatch, lambda *, settings=None, services=None: track_audio_upload()
    )
    monkeypatch.setattr(termux_watch, "upload_artifacts_to_drive", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(termux_watch, "verify_uploaded_audio", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        termux_watch, "ensure_api_key", lambda *, settings=None, services=None: "key"
    )
    monkeypatch.setattr(
        termux_watch,
        "detect_language",
        lambda **_kwargs: SimpleNamespace(language="DE", source="test", confidence=1.0),
    )
    monkeypatch.setattr(termux_watch, "transcribe_audio", lambda **_kwargs: [])
    monkeypatch.setattr(termux_watch, "save_transcription", _fake_save_transcription)
    _mock_successful_preprocess(monkeypatch)
    monkeypatch.setattr(termux_watch, "run_reports", lambda **_kwargs: [])
    monkeypatch.setattr(termux_watch, "send_mail", capture_send_mail)
    monkeypatch.setenv("TERMUX_OUTPUT_DIR", str(tmp_path / "output"))

    process_audio_file(
        audio, state, notifier, settings=capture_settings(), services=build_services()
    )

    assert uploaded["audio_calls"] == 1
    assert sent["subject"] is not None
    assert "Mail delivery failed" in sent["subject"]
    assert "success mail could not be delivered" in sent["body"]
    stored = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    statuses = [entry["status"] for entry in stored["processed"].values()]
    assert statuses == ["failed"]


def test_classify_rclone_timeout():
    category, reason = classify_workflow_error(RcloneError("rclone timed out after 120s (list)"))
    assert category == "Drive timeout"
    assert reason == "Drive timeout"


def test_classify_local_transcription_error():
    category, reason = classify_workflow_error(LocalTranscriptionError("whisper-cli failed"))
    assert category == "Local transcription failed"
    assert reason == "Local transcription failed"


def test_build_success_mail_body_includes_local_backend(tmp_path):
    body = build_success_mail_body(
        audio_path=tmp_path / "note.m4a",
        language="DE",
        drive_folder="gdrive:Audio/folder",
        transcript_path=tmp_path / "transcript.txt",
        cleaned_transcript_path=tmp_path / "transcript_bereinigt.txt",
        context_label="Privat",
        language_source="whisper_local",
        transcription_backend="local",
        transcription_model="/home/user/whisper.cpp/models/ggml-medium.bin",
        report_paths=[tmp_path / "summary.md"],
    )

    assert "Transcription backend: local" in body
    assert "ggml-medium.bin" in body
    assert "transcript_bereinigt.txt" in body


def test_backup_audio_continues_when_verify_times_out(tmp_path, monkeypatch):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    state = ProcessedState(tmp_path / "state.json", delete_original=True)
    notifier = termux_watch.Notifier(use_android_notifications=False)
    monkeypatch.setattr(termux_watch, "wait_for_stable_file", lambda *a, **k: None)
    _mock_valid_duration(monkeypatch)
    monkeypatch.setattr(termux_watch, "send_mail", lambda **k: None)
    monkeypatch.setenv("TERMUX_MAX_RETRIES", "0")
    monkeypatch.setenv("TERMUX_OUTPUT_DIR", str(tmp_path / "output"))
    result = termux_watch.safe.Verification(
        "unverified", "drive", "audio", reason="verification timed out"
    )
    monkeypatch.setattr(
        termux_watch.safe, "ensure_remote_copy", lambda *a, settings=None, services=None: result
    )
    monkeypatch.setattr(
        termux_watch, "_run_analysis_workflow", lambda *a, **k: pytest.fail("analysis ran")
    )
    process_audio_file(
        audio, state, notifier, settings=capture_settings(), services=build_services()
    )
    assert audio.exists()
    entry = next(iter(json.loads(state.path.read_text())["processed"].values()))
    assert entry["status"] == "failed" and entry["backup_status"] == "unverified"
    assert not state.is_processed(termux_watch.file_signature(audio))


def test_backup_audio_fails_when_copyto_times_out(tmp_path, monkeypatch):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    state = ProcessedState(tmp_path / "state.json", delete_original=True)
    notifier = termux_watch.Notifier(use_android_notifications=False)

    class TimeoutRemote:
        remote = "drive"

        def objects(self, path, *, settings=None, services=None):
            return []

        def upload(self, path, target, *, settings=None, services=None):
            raise subprocess.TimeoutExpired("rclone copyto", 1)

    monkeypatch.setattr(termux_watch, "wait_for_stable_file", lambda *a, **k: None)
    _mock_valid_duration(monkeypatch)
    monkeypatch.setattr(termux_watch.safe, "RcloneRemote", lambda *a, **k: TimeoutRemote())
    monkeypatch.setattr(
        termux_watch, "_run_analysis_workflow", lambda *a, **k: pytest.fail("analysis ran")
    )
    monkeypatch.setattr(termux_watch, "send_mail", lambda **k: None)
    monkeypatch.setenv("TERMUX_MAX_RETRIES", "0")
    monkeypatch.setenv("TERMUX_OUTPUT_DIR", str(tmp_path / "output"))
    process_audio_file(
        audio, state, notifier, settings=capture_settings(), services=build_services()
    )
    assert audio.exists()
    entry = next(iter(json.loads(state.path.read_text())["processed"].values()))
    assert entry["status"] == "failed" and entry["backup_status"] == "missing"
    assert not state.is_processed(termux_watch.file_signature(audio))


def test_process_audio_file_logs_remote_failure(tmp_path, monkeypatch):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    state = ProcessedState(tmp_path / "state.json")
    notifier = termux_watch.Notifier(use_android_notifications=False)
    monkeypatch.setattr(termux_watch, "wait_for_stable_file", lambda *a, **k: None)
    _mock_valid_duration(monkeypatch)
    result = termux_watch.safe.Verification("unverified", "drive", "audio", reason="remote error")
    monkeypatch.setattr(
        termux_watch.safe, "ensure_remote_copy", lambda *a, settings=None, services=None: result
    )
    monkeypatch.setattr(termux_watch, "send_mail", lambda **k: None)
    monkeypatch.setenv("TERMUX_MAX_RETRIES", "0")
    monkeypatch.setenv("TERMUX_OUTPUT_DIR", str(tmp_path / "output"))
    process_audio_file(
        audio, state, notifier, settings=capture_settings(), services=build_services()
    )
    run_log = next((tmp_path / "output").iterdir()) / "run.log"
    assert "remote error" in run_log.read_text()
    assert audio.exists()


def test_process_audio_file_keeps_run_log_on_success(tmp_path, monkeypatch):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    state = ProcessedState(tmp_path / "state.json")
    notifier = termux_watch.Notifier(use_android_notifications=False)

    monkeypatch.setattr(termux_watch, "wait_for_stable_file", lambda *_args, **_kwargs: None)
    _mock_valid_duration(monkeypatch)
    _mock_successful_drive_backup(monkeypatch)
    monkeypatch.setattr(
        termux_watch, "ensure_api_key", lambda *, settings=None, services=None: "key"
    )
    monkeypatch.setattr(
        termux_watch,
        "detect_language",
        lambda **_kwargs: SimpleNamespace(language="DE", source="test", confidence=1.0),
    )
    monkeypatch.setattr(termux_watch, "transcribe_audio", lambda **_kwargs: [])
    monkeypatch.setattr(termux_watch, "save_transcription", _fake_save_transcription)
    _mock_successful_preprocess(monkeypatch)
    monkeypatch.setattr(termux_watch, "run_reports", lambda **_kwargs: [])
    monkeypatch.setattr(termux_watch, "send_mail", lambda **_kwargs: None)
    monkeypatch.setenv("TERMUX_OUTPUT_DIR", str(tmp_path / "output"))

    process_audio_file(
        audio, state, notifier, settings=capture_settings(), services=build_services()
    )

    output_dirs = list((tmp_path / "output").iterdir())
    assert len(output_dirs) == 1
    assert (output_dirs[0] / "run.log").exists()
    assert "Completed successfully" in (output_dirs[0] / "run.log").read_text(encoding="utf-8")

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import audioanalysis.adapters.asr.transcription as asr_transcription
import audioanalysis.adapters.llm.routing as llm_routing
import audioanalysis.adapters.storage.analysis as storage_analysis
import audioanalysis.adapters.storage.identity as storage_identity
import audioanalysis.adapters.storage.requirements as storage_requirements
import audioanalysis.adapters.storage.transcripts as storage_transcripts
import audioanalysis.infrastructure.ffmpeg as infrastructure_ffmpeg
from audioanalysis.application import batch as workflow
from audioanalysis.application import pipeline
from audioanalysis.application.evaluations import builtins as evaluation_builtins
from audioanalysis.bootstrap import build_services
from audioanalysis.cli import main as cli_main
from audioanalysis.config.environment import capture_settings
from audioanalysis.core.settings_flags import setting_flag
from audioanalysis.core.transcript import ContextClassification


@pytest.fixture(autouse=True)
def configured_asr(monkeypatch):
    monkeypatch.setattr(workflow, "validate_asr", lambda _, *, settings=None, services=None: None)


def _install_process_file_mocks(
    monkeypatch,
    *,
    context_id: str = "privat",
    context_label: str = "Privat",
    settings=None,
    services=None,
):
    def fake_transcribe_audio(**kwargs):
        return [
            {
                "chunk_index": 0,
                "chunk_name": "chunk_0000.wav",
                "chunk_path": "chunk_0000.wav",
                "text": "lokal roh",
                "language": "de",
                "local_asr_engine": "whisper_cpp",
                "asr_model": "ggml-large-v3",
            }
        ]

    def fake_save_transcription(transcriptions, audio_path, language, output_dir, **kwargs):
        layout = kwargs["layout"]
        layout.run_dir.mkdir(parents=True, exist_ok=True)
        text = "\n\n".join(item["text"] for item in transcriptions)
        layout.transcript_path.write_text(text, encoding="utf-8")
        layout.transcript_json_path.write_text(
            json.dumps(
                {
                    "combined_text": text,
                    "local_asr_engine": "whisper_cpp",
                    "asr_model": "ggml-large-v3",
                }
            ),
            encoding="utf-8",
        )
        return {
            "text_path": layout.transcript_path,
            "json_path": layout.transcript_json_path,
            "timestamp": "20260709_120000",
        }

    def fake_correct_transcript_file(transcript_path, **kwargs):
        cleaned_path = kwargs["cleaned_path"]
        cleaned_path.write_text("lokal bereinigt", encoding="utf-8")
        return SimpleNamespace(
            cleaned_path=cleaned_path,
            classification=ContextClassification(
                context_id=context_id, label=context_label, is_failure=False
            ),
        )

    calls = {"analyze": 0, "requirements": 0, "topics": 0}

    def fake_analyze_transcript(*_args, **_kwargs):
        calls["analyze"] += 1
        return "# analyse"

    def fake_save_report(report, *, layout, settings=None, services=None):
        layout.analysis_path.write_text(report, encoding="utf-8")
        return layout.analysis_path

    def fake_classify_requirement_topics(*_args, **_kwargs):
        calls["topics"] += 1
        return {"topics_present": ["software_produkte"], "topics": []}

    def fake_save_topic_classification_report(*_args, **kwargs):
        layout = kwargs["layout"]
        layout.topic_classification_path.write_text("{}", encoding="utf-8")
        return layout.topic_classification_path

    def fake_extract_requirements_from_transcript(*_args, **_kwargs):
        calls["requirements"] += 1
        return {
            "requirements": [{"statement": "Test"}],
            "topic_classification": {"topics_present": ["software_produkte"]},
        }

    def fake_save_requirements_report(requirements_data, *, layout, settings=None, services=None):
        layout.requirements_path.write_text(json.dumps(requirements_data), encoding="utf-8")
        return layout.requirements_path

    monkeypatch.setattr(asr_transcription, "transcribe_audio", fake_transcribe_audio)
    monkeypatch.setattr(
        storage_transcripts,
        "save_transcription",
        fake_save_transcription,
    )
    monkeypatch.setattr(
        pipeline,
        "resolve_recording_label",
        lambda *_args, settings=None, services=None: "test-notiz",
    )
    monkeypatch.setattr(pipeline, "correct_transcript_file", fake_correct_transcript_file)
    monkeypatch.setattr(evaluation_builtins, "analyze_transcript", fake_analyze_transcript)
    monkeypatch.setattr(storage_analysis, "save_report", fake_save_report)
    monkeypatch.setattr(
        evaluation_builtins, "classify_requirement_topics", fake_classify_requirement_topics
    )
    monkeypatch.setattr(
        storage_requirements,
        "save_topic_classification_report",
        fake_save_topic_classification_report,
    )
    monkeypatch.setattr(
        evaluation_builtins,
        "extract_requirements_from_transcript",
        fake_extract_requirements_from_transcript,
    )
    monkeypatch.setattr(
        storage_requirements,
        "save_requirements_report",
        fake_save_requirements_report,
    )
    monkeypatch.setattr(
        evaluation_builtins,
        "classify_folders_from_transcript",
        lambda *_args, **_kwargs: {
            "primary": {"folder": "Meetings/Sonst", "confidence": 0.7},
            "candidates": [],
        },
    )
    monkeypatch.setattr(
        evaluation_builtins,
        "tag_transcript_document",
        lambda *_args, **_kwargs: {"tags": {"title": "Test", "keywords": []}},
    )
    monkeypatch.setattr(
        storage_identity,
        "create_transcript_id",
        lambda *_args, **_kwargs: ("TID-TEST", Path("TID-TEST.txt")),
    )
    return calls


def test_pipeline_skips_analysis_and_requirements_by_default(monkeypatch, tmp_path):
    calls = _install_process_file_mocks(monkeypatch)
    monkeypatch.delenv("PIPELINE_ANALYSIS_ENABLED", raising=False)
    monkeypatch.delenv("PIPELINE_REQUIREMENTS_ENABLED", raising=False)

    audio = tmp_path / "20260709_120000_note.m4a"
    audio.write_bytes(b"audio")

    result = pipeline.process_file(
        audio_path=audio,
        language="DE",
        output_dir=tmp_path / "output",
        conversation_context=None,
        settings=capture_settings(),
        services=build_services(),
    )

    assert calls == {"analyze": 0, "requirements": 0, "topics": 0}
    assert result["report"] is None
    assert result["requirements"] is None
    meta = json.loads((result["run_dir"] / "meta.json").read_text(encoding="utf-8"))
    assert meta["artifacts"]["analysis"] is None
    assert meta["artifacts"]["requirements"] is None
    assert (result["run_dir"] / "execution_report.json").is_file()


def test_pipeline_runs_analysis_when_enabled(monkeypatch, tmp_path):
    calls = _install_process_file_mocks(monkeypatch)
    monkeypatch.setenv("PIPELINE_ANALYSIS_ENABLED", "true")
    monkeypatch.delenv("PIPELINE_REQUIREMENTS_ENABLED", raising=False)

    audio = tmp_path / "20260709_120000_note.m4a"
    audio.write_bytes(b"audio")

    result = pipeline.process_file(
        audio_path=audio,
        language="DE",
        output_dir=tmp_path / "output",
        conversation_context=None,
        settings=capture_settings(),
        services=build_services(),
    )

    assert calls == {"analyze": 1, "requirements": 0, "topics": 0}
    assert result["report"] is not None
    assert result["requirements"] is None


def test_pipeline_runs_requirements_when_enabled_for_business_context(monkeypatch, tmp_path):
    calls = _install_process_file_mocks(
        monkeypatch,
        context_id="geschaeftlich_softdev",
        context_label="Geschäftlich Softdev",
    )
    monkeypatch.delenv("PIPELINE_ANALYSIS_ENABLED", raising=False)
    monkeypatch.setenv("PIPELINE_REQUIREMENTS_ENABLED", "true")

    audio = tmp_path / "20260709_120000_note.m4a"
    audio.write_bytes(b"audio")

    result = pipeline.process_file(
        audio_path=audio,
        language="DE",
        output_dir=tmp_path / "output",
        conversation_context=None,
        settings=capture_settings(),
        services=build_services(),
    )

    assert calls == {"analyze": 0, "requirements": 1, "topics": 1}
    assert result["report"] is None
    assert result["requirements"] is not None


def test_pipeline_runs_topic_classification_without_full_requirements(monkeypatch, tmp_path):
    calls = _install_process_file_mocks(
        monkeypatch,
        context_id="geschaeftlich_softdev",
        context_label="Geschäftlich Softdev",
    )
    monkeypatch.delenv("PIPELINE_ANALYSIS_ENABLED", raising=False)
    monkeypatch.delenv("PIPELINE_REQUIREMENTS_ENABLED", raising=False)
    monkeypatch.setenv("PIPELINE_TOPIC_CLASSIFICATION_ENABLED", "true")

    audio = tmp_path / "20260709_120000_note.m4a"
    audio.write_bytes(b"audio")

    result = pipeline.process_file(
        audio_path=audio,
        language="DE",
        output_dir=tmp_path / "output",
        conversation_context=None,
        settings=capture_settings(),
        services=build_services(),
    )

    assert calls == {"analyze": 0, "requirements": 0, "topics": 1}
    assert result["requirements"] is None
    assert (result["run_dir"] / "topic_classification.json").is_file()


def test_pipeline_persists_topics_alongside_requirements_without_second_llm_call(
    monkeypatch, tmp_path
):
    calls = _install_process_file_mocks(monkeypatch, context_id="geschaeftlich_softdev")
    monkeypatch.setenv("PIPELINE_REQUIREMENTS_ENABLED", "true")
    monkeypatch.setenv("PIPELINE_TOPIC_CLASSIFICATION_ENABLED", "true")
    audio = tmp_path / "note.wav"
    audio.write_bytes(b"audio")
    result = pipeline.process_file(
        audio, "DE", tmp_path / "out", None, settings=capture_settings(), services=build_services()
    )
    assert calls["requirements"] == 1 and calls["topics"] == 1
    assert (result["run_dir"] / "topic_classification.json").is_file()
    meta = json.loads((result["run_dir"] / "meta.json").read_text())
    assert meta["artifacts"]["topic_classification"]
    report = json.loads((result["run_dir"] / "execution_report.json").read_text())
    topic_steps = [s for s in report["steps"] if s["name"] == "classify_requirement_topics"]
    assert len(topic_steps) == 1 and topic_steps[0]["status"] == "ok"


def test_pipeline_skips_requirements_when_context_not_business(monkeypatch, tmp_path):
    calls = _install_process_file_mocks(monkeypatch, context_id="privat", context_label="Privat")
    monkeypatch.delenv("PIPELINE_ANALYSIS_ENABLED", raising=False)
    monkeypatch.setenv("PIPELINE_REQUIREMENTS_ENABLED", "true")

    audio = tmp_path / "20260709_120000_note.m4a"
    audio.write_bytes(b"audio")

    result = pipeline.process_file(
        audio_path=audio,
        language="DE",
        output_dir=tmp_path / "output",
        conversation_context=None,
        settings=capture_settings(),
        services=build_services(),
    )

    assert calls == {"analyze": 0, "requirements": 0, "topics": 0}
    assert result["requirements"] is None


def test_main_enables_steps_from_cli_flags(monkeypatch, tmp_path):
    monkeypatch.delenv("PIPELINE_ANALYSIS_ENABLED", raising=False)
    monkeypatch.delenv("PIPELINE_REQUIREMENTS_ENABLED", raising=False)
    monkeypatch.setattr(
        infrastructure_ffmpeg,
        "configure_ffmpeg",
        lambda *_args, **_kwargs: True,
    )
    monkeypatch.setattr(
        llm_routing.ProfileModelRouter,
        "preflight_steps",
        lambda self, *args, **kwargs: {},
    )
    observed = {}

    def process(*args, **kwargs):
        observed["analysis"] = setting_flag(
            "PIPELINE_ANALYSIS_ENABLED", settings=kwargs["settings"]
        )
        observed["requirements"] = setting_flag(
            "PIPELINE_REQUIREMENTS_ENABLED", settings=kwargs["settings"]
        )
        run = tmp_path / "output" / "run"
        run.mkdir(parents=True, exist_ok=True)
        (run / "execution_report.json").write_text('{"status":"ok"}')
        (run / "transcript_bereinigt.txt").write_text("Synthetic text")
        return {"language": "DE", "run_dir": run}

    monkeypatch.setattr(pipeline, "process_file", process)

    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")

    exit_code = cli_main(
        [
            "run",
            *[
                str(audio),
                "--language",
                "DE",
                "--output-dir",
                str(tmp_path / "output"),
                "--analysis",
                "--requirements",
            ],
        ],
        settings=capture_settings(),
    )

    assert exit_code == 0
    assert observed["analysis"] is True
    assert observed["requirements"] is True


def test_local_main_preflight_and_no_cloud(monkeypatch, tmp_path, capsys):
    import smtplib
    import subprocess

    monkeypatch.chdir(tmp_path)
    for key in ("OPENAI_API_KEY", "GDRIVE_REMOTE", "GDRIVE_BASE_DIR"):
        monkeypatch.delenv(key, raising=False)
    _install_process_file_mocks(monkeypatch)
    monkeypatch.setattr(
        infrastructure_ffmpeg,
        "configure_ffmpeg",
        lambda *_, settings=None, services=None: True,
    )
    monkeypatch.setattr(
        llm_routing.ProfileModelRouter,
        "preflight_steps",
        lambda self, *args, **kwargs: {},
    )
    monkeypatch.setattr(
        llm_routing.ProfileModelRouter,
        "model_for_step",
        lambda self, step, *, settings=None, services=None: self.profile.models[
            self.profile.steps[step]
        ],
    )
    real_run = subprocess.run

    def guarded_run(command, *args, **kwargs):
        assert "rclone" not in str(command).lower()
        assert "onedrive" not in str(command).lower()
        return real_run(command, *args, **kwargs)

    def no_smtp(*args, **kwargs):
        raise AssertionError("SMTP called")

    monkeypatch.setattr(subprocess, "run", guarded_run)
    monkeypatch.setattr(smtplib, "SMTP", no_smtp)
    transcribe = asr_transcription.transcribe_audio

    def checked_transcribe(**kwargs):
        preflight = capsys.readouterr().out
        assert f"output={tmp_path / 'out'}" in preflight
        assert "ASR=" in preflight and "LLM=" in preflight
        return transcribe(**kwargs)

    monkeypatch.setattr(asr_transcription, "transcribe_audio", checked_transcribe)
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    assert (
        cli_main(
            ["run", *[str(audio), "--output-dir", "out", "--language", "DE"]],
            settings=capture_settings(),
        )
        == 0
    )
    assert not list(tmp_path.rglob("*OneDrive*"))

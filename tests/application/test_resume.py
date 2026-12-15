import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest

import audioanalysis.infrastructure.ffmpeg as infrastructure_ffmpeg
from audioanalysis.adapters.llm.routing import ProfileModelRouter
from audioanalysis.application import batch as workflow
from audioanalysis.application import resume
from audioanalysis.application.evaluations import builtins as evaluation_builtins
from audioanalysis.bootstrap import build_services
from audioanalysis.config.environment import capture_settings
from audioanalysis.config.workflow import resolve_config


def test_resume_analysis_needs_no_asr_and_delivers_current_report(tmp_path, monkeypatch):
    run = tmp_path / "out/run"
    run.mkdir(parents=True)
    (run / "transcript_bereinigt.txt").write_text("Synthetic text")
    (run / "context_classification.json").write_text('{"context_id":"privat"}')
    (run / "execution_report.json").write_text(
        json.dumps(
            {
                "version": 1,
                "status": "failed",
                "steps": [
                    {"name": "transcribe", "status": "ok"},
                    {"name": "analyze_transcript", "status": "failed"},
                ],
                "errors": [{"step": "analyze_transcript", "message": "old failure"}],
                "artifacts": {},
            }
        )
    )
    monkeypatch.setattr(
        workflow,
        "validate_asr",
        lambda _, *, settings=None, services=None: pytest.fail("ASR must not run"),
    )
    monkeypatch.setattr(
        infrastructure_ffmpeg,
        "configure_ffmpeg",
        lambda _, *, settings=None, services=None: pytest.fail("FFmpeg not needed"),
    )
    monkeypatch.setattr(
        ProfileModelRouter, "preflight_steps", lambda *_, settings=None, services=None: {}
    )
    monkeypatch.setattr(
        evaluation_builtins, "analyze_transcript", lambda *a, **k: "# Synthetic analysis"
    )
    settings = resolve_config(
        SimpleNamespace(output_dir=str(tmp_path / "out"), archive_dir=str(tmp_path / "archive")),
        settings=capture_settings(),
    )
    result = resume.resume_run(
        run, settings, steps=["analysis"], settings=capture_settings(), services=build_services()
    )
    assert result["status"] == "completed"
    assert (run / "analysis.md").is_file()
    assert list(run.glob("execution_report_before_resume_*.json"))
    assert json.loads((run / "execution_report.json").read_text())["status"] == "ok"
    archive = Path(result["delivery"]["recordings"][0])
    with zipfile.ZipFile(archive) as handle:
        assert json.loads(handle.read("execution_report.json"))["status"] == "ok"
        assert "analysis.md" in handle.namelist()


def test_resume_delivery_failure_is_visible_and_keeps_analysis(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    (run / "transcript_bereinigt.txt").write_text("Synthetic text")
    (run / "context_classification.json").write_text('{"context_id":"privat"}')
    monkeypatch.setattr(
        ProfileModelRouter, "preflight_steps", lambda *_, settings=None, services=None: {}
    )
    monkeypatch.setattr(evaluation_builtins, "analyze_transcript", lambda *a, **k: "# Analysis")
    monkeypatch.setattr(
        resume,
        "deliver_runs",
        lambda *_, settings=None, services=None: (_ for _ in ()).throw(
            OSError("archive unavailable")
        ),
    )
    settings = resolve_config(
        SimpleNamespace(output_dir=str(tmp_path / "out")), settings=capture_settings()
    )
    result = resume.resume_run(
        run, settings, steps=["analysis"], settings=capture_settings(), services=build_services()
    )
    assert result["status"] == "partial"
    assert "archive unavailable" in result["errors"][0]
    assert (run / "analysis.md").is_file()


def test_resume_remaining_steps_use_real_interfaces_and_writers(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    (run / "transcript_bereinigt.txt").write_text("Synthetic text")
    (run / "context_classification.json").write_text('{"context_id":"geschaeftlich_softdev"}')
    monkeypatch.setattr(
        ProfileModelRouter, "preflight_steps", lambda *_, settings=None, services=None: {}
    )
    for name, response in (
        ("classify_folders_from_transcript", {"primary": None}),
        ("tag_transcript_document", {"tags": {"title": "Resumed title"}}),
        ("classify_requirement_topics", {"topics_present": []}),
        ("extract_requirements_from_transcript", {"requirements": []}),
    ):
        monkeypatch.setattr(
            evaluation_builtins,
            name,
            create_autospec(getattr(evaluation_builtins, name), return_value=response),
        )
    settings = resolve_config(
        SimpleNamespace(output_dir=str(tmp_path / "output")), settings=capture_settings()
    )
    result = resume.resume_run(
        run,
        settings,
        steps=["folders", "tagging", "topics", "requirements"],
        settings=capture_settings(),
        services=build_services(),
    )
    assert result["status"] == "completed", result
    for name in (
        "folder_classification.json",
        "tags.json",
        "topic_classification.json",
        "requirements.json",
    ):
        assert (run / name).is_file()


def test_current_run_tagging_preserves_classification_and_source(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    (run / "transcript_bereinigt.txt").write_text("Synthetic text")
    (run / "context_classification.json").write_text(
        json.dumps({"context_id": "geschaeftlich_softdev", "context_label": "Softwareentwicklung"})
    )
    (run / "folder_classification.json").write_text(
        json.dumps({"primary": {"folder": "Projekte/Projekt-Alpha"}})
    )
    monkeypatch.setattr(
        ProfileModelRouter, "preflight_steps", lambda *_, settings=None, services=None: {}
    )
    tag = create_autospec(
        evaluation_builtins.tag_transcript_document, return_value={"tags": {"title": "Synthetic"}}
    )
    monkeypatch.setattr(evaluation_builtins, "tag_transcript_document", tag)
    settings = resolve_config(
        SimpleNamespace(output_dir=str(tmp_path / "output")), settings=capture_settings()
    )
    result = resume.resume_run(
        run, settings, steps=["tagging"], settings=capture_settings(), services=build_services()
    )
    assert result["status"] == "completed"
    assert tag.call_args.kwargs["context_label"] == "Softwareentwicklung"
    assert tag.call_args.kwargs["folder"] == "Projekte/Projekt-Alpha"
    assert tag.call_args.kwargs["source_file"] == str(run / "transcript_bereinigt.txt")

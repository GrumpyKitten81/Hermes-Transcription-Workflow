import json
import os
import shutil
import subprocess
import sys

import pytest

import audioanalysis.adapters.llm.routing as llm_routing
import audioanalysis.infrastructure.ffmpeg as infrastructure_ffmpeg
from audioanalysis.application import batch as workflow
from audioanalysis.application import pipeline
from audioanalysis.application.evaluations import builtins as evaluation_builtins
from audioanalysis.bootstrap import build_services
from audioanalysis.cli import main as cli_main
from audioanalysis.cli import transcribe as main
from audioanalysis.config.environment import capture_settings
from audioanalysis.core.llm import LocalModelError
from audioanalysis.infrastructure.http import OpenAIRestError
from tests.application.test_pipeline_steps import _install_process_file_mocks


@pytest.fixture(autouse=True)
def configured_asr(monkeypatch):
    monkeypatch.setattr(workflow, "validate_asr", lambda _, *, settings=None, services=None: None)


def test_core_imports_without_integrations():
    code = """
import importlib, importlib.abc, sys
blocked = ("watchdog", "smtplib", "audioanalysis.adapters.termux", "integrations", "hermes")
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if any(fullname == p or fullname.startswith(p + ".") for p in blocked):
   raise ImportError("blocked integration: " + fullname)
sys.meta_path.insert(0, Block())
for name in ("cli.transcribe", "application.pipeline", "config.profiles", "adapters.llm.routing",
 "config.routing",
 "adapters.asr.transcription", "processing.correction", "processing.analysis",
 "processing.requirements",
 "processing.tagging", "processing.folders", "application.reporting", "adapters.storage.layout",
 "adapters.storage.delivery", "adapters.storage.catalog"):
 importlib.import_module("audioanalysis." + name)
assert not any(n == p or n.startswith(p + ".") for n in sys.modules for p in blocked)
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_arbitrary_cwd_and_exitcodes(tmp_path):
    env = os.environ.copy()
    env.pop("AUDIOANALYSIS_ARCHIVE_DIR", None)
    executable = shutil.which("audioanalysis")
    assert executable
    for command in (
        "transcribe",
        "run",
        "doctor",
        "resume",
        "tag",
        "delivery",
        "index",
        "archive",
        "output",
        "watch",
        "job",
        "inbox",
        "schedule",
    ):
        result = subprocess.run(
            [executable, command, "--help"], cwd=tmp_path, env=env, capture_output=True, text=True
        )
        assert result.returncode == 0 and "usage:" in result.stdout.lower()
    missing = str(tmp_path / "missing.wav")
    for args, expected in (
        (["transcribe", missing, "DE"], 1),
        (["run", missing], 1),
        (["transcribe", missing, "FR"], 2),
        (["run"], 2),
        (["index"], 2),
        (["index", "--archive-dir", missing], 1),
    ):
        result = subprocess.run(
            [executable, *args], cwd=tmp_path, env=env, capture_output=True, text=True
        )
        assert result.returncode == expected, (args, result.stderr)
        assert result.stderr.strip() and "Traceback" not in result.stderr


@pytest.mark.parametrize(
    "error", [FileNotFoundError("missing model"), OpenAIRestError("provider timeout")]
)
def test_single_missing_model_and_provider_error(monkeypatch, tmp_path, capsys, error):
    audio = tmp_path / "input.wav"
    audio.touch()
    monkeypatch.setenv("TRANSCRIPTION_BACKEND", "local")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(main, "configure_ffmpeg", lambda *_, settings=None, services=None: True)

    def fail(**kwargs):
        assert kwargs["fail_fast"] is True
        raise error

    monkeypatch.setattr(main, "transcribe_audio", fail)
    assert (
        main.main(
            [str(audio), "DE", "--output-dir", str(tmp_path / "out")],
            settings=capture_settings(),
            services=build_services(),
        )
        == 1
    )
    assert str(error) in capsys.readouterr().err


def test_pipeline_provider_error_before_processing(monkeypatch, tmp_path, capsys):
    audio = tmp_path / "input.wav"
    audio.touch()
    monkeypatch.setattr(
        infrastructure_ffmpeg,
        "configure_ffmpeg",
        lambda *_, settings=None, services=None: True,
    )

    def fail(_self, *args, **kwargs):
        raise LocalModelError("provider timeout")

    monkeypatch.setattr(llm_routing.ProfileModelRouter, "preflight_steps", fail)
    assert cli_main(["run", *[str(audio)]], settings=capture_settings()) == 1
    assert "provider timeout" in capsys.readouterr().err


def test_pipeline_partial_and_skipped(monkeypatch, tmp_path):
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
        lambda self, step, *, settings=None, services=None: None,
    )
    monkeypatch.setenv("PIPELINE_TAGGING_ENABLED", "false")
    monkeypatch.setenv("PIPELINE_FOLDER_CLASSIFICATION_ENABLED", "true")
    monkeypatch.setenv("PIPELINE_ANALYSIS_ENABLED", "false")

    def fail(*args, **kwargs):
        raise LocalModelError("optional provider timeout")

    monkeypatch.setattr(evaluation_builtins, "classify_folders_from_transcript", fail)
    audio = tmp_path / "input.wav"
    audio.touch()
    output = tmp_path / "out"
    assert (
        cli_main(
            [
                "run",
                *[
                    str(audio),
                    "--language",
                    "DE",
                    "--output-dir",
                    str(output),
                    "--input-root",
                    str(tmp_path),
                ],
            ],
            settings=capture_settings(),
        )
        == 1
    )
    report_path = next(output.rglob("execution_report.json"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "partial"
    assert any(step["status"] == "warning" for step in report["steps"])
    assert any(step["status"] == "skipped" and step["reason"] for step in report["steps"])
    assert (report_path.parent / "transcript.txt").is_file()
    assert (report_path.parent / "transcript_bereinigt.txt").is_file()


def test_serial_input_root_is_forwarded(monkeypatch, tmp_path):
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
    observed = {}

    def process(audio, **kwargs):
        observed.update(kwargs)
        run = tmp_path / "out" / "run"
        run.mkdir(parents=True, exist_ok=True)
        (run / "execution_report.json").write_text('{"status":"ok"}')
        (run / "transcript_bereinigt.txt").write_text("Synthetic text")
        return {"language": "DE", "run_dir": run}

    monkeypatch.setattr(pipeline, "process_file", process)
    audio = tmp_path / "note.wav"
    audio.touch()
    assert (
        cli_main(
            [
                "run",
                *[str(audio), "--output-dir", str(tmp_path / "out"), "--input-root", str(tmp_path)],
            ],
            settings=capture_settings(),
        )
        == 0
    )
    assert observed["input_root"] == tmp_path.resolve()


def test_invalid_profile_and_missing_input_before_preflight(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        infrastructure_ffmpeg,
        "configure_ffmpeg",
        lambda *_, settings=None, services=None: True,
    )
    audio = tmp_path / "note.wav"
    audio.touch()
    profile = tmp_path / "missing.json"
    assert (
        cli_main(["run", *[str(audio), "--run-profile", str(profile)]], settings=capture_settings())
        == 1
    )
    assert repr(str(profile))[1:-1] in capsys.readouterr().err

    def unexpected(_self, *, settings=None, services=None):
        pytest.fail("preflight must not run for missing input")

    monkeypatch.setattr(
        llm_routing.ProfileModelRouter,
        "preflight_steps",
        unexpected,
    )
    assert cli_main(["run", *[str(tmp_path / "missing.wav")]], settings=capture_settings()) == 1


def test_explicit_invocation_does_not_reload_environment(monkeypatch):
    from audioanalysis import cli
    from audioanalysis.core.ports import Services
    from audioanalysis.core.settings import RuntimeSettings

    def reject(**kwargs):
        raise AssertionError("An explicitly configured invocation must not load .env again")

    monkeypatch.setattr(cli, "load_environment", reject)
    assert cli.main(["--help"], settings=RuntimeSettings(), services=Services()) == 0


def test_doctor_uses_the_injected_provider_router(capsys):
    from dataclasses import replace
    from pathlib import Path
    from types import SimpleNamespace

    from audioanalysis import cli
    from audioanalysis.core.ports import AudioServices, Services, TextServices
    from audioanalysis.core.settings import RuntimeSettings

    def fail(*args):
        raise RuntimeError("injected provider")

    services = Services(
        audio=AudioServices(
            configure_ffmpeg=lambda _: Path("ffmpeg"),
            resolve_whisper_cli=lambda **kwargs: Path("whisper-cli"),
            resolve_whisper_model=lambda **kwargs: Path("model.bin"),
        ),
        text=replace(
            TextServices(),
            create_router=lambda *args, **kwargs: SimpleNamespace(preflight_steps=fail),
        ),
    )
    assert cli.main(["doctor"], settings=RuntimeSettings(), services=services) == 1
    assert "injected provider" in capsys.readouterr().err

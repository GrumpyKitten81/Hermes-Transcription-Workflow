import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import audioanalysis.infrastructure.processes as infrastructure_processes
from audioanalysis.application import jobs
from audioanalysis.bootstrap import build_services
from audioanalysis.config.environment import capture_settings
from audioanalysis.infrastructure.state import write_json


def state_for(tmp_path, command, timeout=5, *, settings=None, services=None):
    state = {
        "job_id": "synthetic",
        "status": "starting",
        "created": time.time(),
        "timeout": timeout,
        "output": str(tmp_path),
        "log": str(tmp_path / "run.log"),
        "command": [sys.executable, "-c", command],
        "cwd": str(tmp_path),
    }
    path = tmp_path / "state.json"
    write_json(path, state)
    return path


def test_unknown_identity_never_claims_running(tmp_path, monkeypatch):
    path = state_for(tmp_path, "pass")
    state = json.loads(path.read_text())
    state.update(status="running", pid=42, identity="old")
    write_json(path, state)
    monkeypatch.setattr(
        infrastructure_processes,
        "identity",
        lambda _, *, settings=None, services=None: "new",
    )
    assert (
        jobs.status(path, settings=capture_settings(), services=build_services())["status"]
        == "unknown"
    )
    with pytest.raises(ValueError, match="identity"):
        jobs.cancel(path, settings=capture_settings(), services=build_services())
    assert not (tmp_path / "cancel.json").exists()


def test_real_worker_verifies_operation_and_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(
        infrastructure_processes,
        "identity",
        lambda _, *, settings=None, services=None: "owned",
    )
    code = """
import json
from pathlib import Path
root = Path.cwd()
run = root / 'run'
run.mkdir()
(run / 'execution_report.json').write_text(json.dumps({
    'version': 1, 'status': 'ok', 'steps': [], 'errors': [], 'artifacts': {}}))
(run / 'transcript_bereinigt.txt').write_text('Synthetic')
(root / '.operations').mkdir()
(root / '.operations/op.json').write_text(json.dumps({
    'status': 'completed', 'files': [{'status':'ok','run_dir':str(run)}], 'errors': []}))
"""
    path = state_for(tmp_path, code)
    jobs.run_worker(path, settings=capture_settings(), services=build_services())
    state = jobs.status(path, settings=capture_settings(), services=build_services())
    assert state["status"] == "completed"
    assert str(tmp_path / "run/transcript_bereinigt.txt") in state["artifacts"]


@pytest.mark.parametrize("cancel,expected", [(False, "timed_out"), (True, "cancelled")])
def test_real_worker_stops_owned_process(tmp_path, monkeypatch, cancel, expected):
    monkeypatch.setattr(
        infrastructure_processes,
        "identity",
        lambda _, *, settings=None, services=None: "owned",
    )
    path = state_for(tmp_path, "import time; time.sleep(60)", timeout=0.1)
    if cancel:
        write_json(tmp_path / "cancel.json", {"requested": time.time()})
    jobs.run_worker(path, settings=capture_settings(), services=build_services())
    state = json.loads(path.read_text())
    assert state["status"] == expected
    assert state["child_pid"] != os.getpid()


def test_invalid_or_missing_result_is_failed(tmp_path):
    assert jobs.result_for(tmp_path, 0)[0] == "failed"
    root = tmp_path / ".operations"
    root.mkdir()
    (root / "operation.json").write_text(json.dumps({"status": "running"}))
    assert jobs.result_for(tmp_path, 0)[0] == "failed"


def test_duplicate_start_does_not_replace_state(tmp_path, monkeypatch):
    audio = tmp_path / "sample.wav"
    audio.touch()
    output = tmp_path / "new output"
    args = SimpleNamespace(
        audio_paths=[str(audio)], output_dir=str(output), timeout=1, model_slot=[], input_root=None
    )
    started = []
    monkeypatch.setattr(jobs.subprocess, "Popen", lambda *a, **k: started.append((a, k)))
    first = jobs.start(args, settings=capture_settings(), services=build_services())
    with pytest.raises(ValueError, match="empty output"):
        jobs.start(args, settings=capture_settings(), services=build_services())
    assert (
        jobs.status(
            Path(first["state_file"]), settings=capture_settings(), services=build_services()
        )["job_id"]
        == first["job_id"]
    )
    assert len(started) == 1
    assert started[0][1]["shell"] is False


def test_job_paths_are_passed_as_arguments(tmp_path, monkeypatch):
    audio = tmp_path / "recording; ' $(echo sentinel).wav"
    audio.touch()
    args = SimpleNamespace(
        audio_paths=[str(audio)],
        output_dir=str(tmp_path / "job"),
        timeout=1,
        model_slot=[],
        input_root=None,
    )
    monkeypatch.setattr(jobs.subprocess, "Popen", lambda *a, **k: None)
    result = jobs.start(args, settings=capture_settings(), services=build_services())
    state = json.loads(Path(result["state_file"]).read_text())
    assert state["command"][-1] == str(audio.resolve())
    assert state["command"][-2] == "--"


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_timeout_must_be_finite_and_positive(tmp_path, timeout):
    args = SimpleNamespace(output_dir=str(tmp_path / "job"), timeout=timeout)
    with pytest.raises(ValueError, match="timeout"):
        jobs.start(args, settings=capture_settings(), services=build_services())
    assert not (tmp_path / "job").exists()


def test_partial_job_exposes_failed_run_artifacts(tmp_path):
    run = tmp_path / "partial"
    run.mkdir()
    transcript = run / "transcript_bereinigt.txt"
    transcript.write_text("Useful partial result")
    (run / "execution_report.json").write_text('{"status":"failed"}')
    (tmp_path / ".operations").mkdir()
    (tmp_path / ".operations/run.json").write_text(
        json.dumps(
            {
                "status": "partial",
                "files": [{"status": "failed", "run_dir": str(run)}],
                "errors": ["analysis failed"],
            }
        )
    )
    state, artifacts, message = jobs.result_for(tmp_path, 1)
    assert state == "partial"
    assert str(transcript) in artifacts
    assert "analysis failed" in message

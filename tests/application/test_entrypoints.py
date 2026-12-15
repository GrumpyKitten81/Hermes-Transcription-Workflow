import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from audioanalysis.adapters.termux import analysis, upload
from audioanalysis.bootstrap import build_services
from audioanalysis.core.settings import RuntimeSettings


@pytest.mark.parametrize(
    "command", [["--help"], ["watch", "analysis", "--help"], ["watch", "upload", "--help"]]
)
def test_module_entrypoint_supports_all_watch_commands(command):
    result = subprocess.run(
        [sys.executable, "-m", "audioanalysis.cli", *command],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


@pytest.mark.parametrize("module", [analysis, upload])
def test_watch_callback_keeps_explicit_settings(module, tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: "/synthetic/" + name)
    monkeypatch.setattr(analysis, "configure_ffmpeg", lambda *args: Path("/synthetic"))
    observed = {}
    monkeypatch.setattr(module, "run_watchdog", lambda **kwargs: observed.update(kwargs) or 0)
    settings = RuntimeSettings({"GDRIVE_REMOTE": "synthetic:", "GDRIVE_BASE_DIR": "recordings"})
    services = build_services()
    assert (
        module.main(
            ["--watch-dir", str(tmp_path / "inbox"), "--state-path", str(tmp_path / "state.json")],
            settings=settings,
            services=services,
        )
        == 0
    )
    callback = observed["process_fn"]
    assert callback.keywords["settings"] is settings
    if module is analysis:
        assert callback.keywords["services"] is services


def test_supervisor_module_processes_state_with_real_identity(tmp_path):
    # Deliberately fail a synthetic child before processing any audio or contacting a model.
    state = {
        "job_id": "synthetic",
        "status": "starting",
        "timeout": 10,
        "output": str(tmp_path),
        "log": str(tmp_path / "run.log"),
        "command": [sys.executable, "-c", "raise SystemExit(7)"],
        "cwd": str(tmp_path),
    }
    path = tmp_path / "state.json"
    path.write_text(json.dumps(state), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "audioanalysis.cli.worker", str(path)],
        capture_output=True,
        text=True,
        timeout=20,
        env=dict(os.environ),
    )
    assert result.returncode == 0, result.stderr
    terminal = json.loads(path.read_text(encoding="utf-8"))
    assert terminal["status"] == "failed"
    assert terminal["exit_code"] == 7
    assert terminal["identity"]

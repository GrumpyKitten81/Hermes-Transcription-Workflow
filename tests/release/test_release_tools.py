import importlib
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from scripts.release import run_local_ci

pytest.importorskip("tomllib", reason="Package verification requires Python 3.12")
install = importlib.import_module("scripts.release.pkg_checks.install")


@pytest.mark.parametrize("platform", ["win32", "linux", "darwin"])
def test_package_checks_use_native_console_launcher(tmp_path, monkeypatch, platform):
    calls = []

    def run(command, **_):
        calls.append(command)
        return SimpleNamespace(stdout="[]" if "list" in command else "pip 25.0 from venv")

    monkeypatch.setattr(install, "run", run)
    monkeypatch.setattr(install.sys, "platform", platform)
    install.check(tmp_path / "package.whl", tmp_path, {"audioanalysis": "audioanalysis.cli:main"})
    scripts = tmp_path / "wheel/venv" / ("Scripts" if platform == "win32" else "bin")
    command = "audioanalysis.exe" if platform == "win32" else "audioanalysis"
    assert [str(scripts / command), "--help"] in calls


def test_local_ci_missing_tools_cannot_report_success(monkeypatch, capsys):
    monkeypatch.setattr(
        run_local_ci.shutil, "which", lambda _, *, settings=None, services=None: None
    )
    assert run_local_ci.main([]) == 1
    assert "Missing required" in capsys.readouterr().err


@pytest.mark.skipif(shutil.which("pwsh") is None, reason="PowerShell not installed")
def test_powershell_parser_detects_syntax_without_execution(tmp_path):
    parser = Path(__file__).resolve().parents[2] / "scripts/release/check_powershell.ps1"
    script = tmp_path / "broken.ps1"
    script.write_text("function Broken {\n")
    manifest = tmp_path / "files.json"
    manifest.write_text(json.dumps([str(script)]))
    result = subprocess.run(
        ["pwsh", "-NoProfile", "-NonInteractive", "-File", str(parser), "-Manifest", str(manifest)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "FAIL:" in result.stdout


def test_package_source_manifest_excludes_local_metadata(tmp_path):
    from scripts.release.pkg_checks.build import package_source_paths

    package = tmp_path / "audioanalysis"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / ".DS_Store").write_bytes(b"synthetic metadata")
    (package / "__pycache__").mkdir()
    (package / "__pycache__/cached.pyc").write_bytes(b"synthetic cache")
    assert package_source_paths(package) == {"audioanalysis/__init__.py"}

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from scripts.release import run_local_ci as ci

pytestmark = pytest.mark.skipif(
    sys.version_info[:2] != (3, 12), reason="Release tooling requires Python 3.12"
)


@pytest.mark.parametrize("missing", ci.TOOLS)
def test_missing_required_tool_fails_before_running_gates(monkeypatch, capsys, missing):
    monkeypatch.setattr(ci.shutil, "which", lambda tool: None if tool == missing else tool)
    monkeypatch.setattr(ci, "run_step", lambda *_: pytest.fail("must not run gates"))
    assert ci.main([]) == 1
    output = capsys.readouterr()
    assert f"Missing required tool: {missing}" in output.err
    assert "LOCAL CI PASSED" not in output.out


def test_wrong_poetry_version_is_a_failure(monkeypatch):
    monkeypatch.setattr(ci.shutil, "which", lambda tool: tool)
    monkeypatch.setattr(
        ci.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="Poetry (version 2.3.0)\n"),
    )
    assert "Poetry 2.4.1 is required" in ci.prerequisites()


def test_wrong_python_version_is_a_failure(monkeypatch):
    monkeypatch.setattr(ci.sys, "version_info", (3, 10))
    assert "Python 3.12 is required" in ci.prerequisites()


@pytest.mark.parametrize("failed", ["Packages", "PowerShell", "Workflow actions"])
def test_required_gate_failure_survives_to_final_result(monkeypatch, tmp_path, capsys, failed):
    monkeypatch.setattr(ci, "prerequisites", lambda: [])
    monkeypatch.setattr(ci, "run_step", lambda name, _: name != failed)
    monkeypatch.setattr(ci.platform, "platform", lambda: "test-platform")

    def git_output(command, **kwargs):
        if command[1] == "ls-files":
            return b"scripts/a.sh\0scripts/b.ps1\0.github/workflows/minimal.yml\0"
        value = b"" if command[1] == "status" else b"candidate\n"
        return value.decode() if kwargs.get("text") else value

    monkeypatch.setattr(ci.subprocess, "check_output", git_output)
    assert ci.main(["--output-dir", str(tmp_path)]) == 1
    assert "LOCAL CI PASSED" not in capsys.readouterr().out
    report = json.loads((tmp_path / "local-ci.json").read_text())
    assert report["results"][failed] == "failed"


@pytest.mark.parametrize("platform", ["win32", "linux", "darwin"])
@pytest.mark.parametrize("filename", ["package.whl", "package.tar.gz"])
def test_native_venv_interpreter_and_console_launchers(monkeypatch, tmp_path, platform, filename):
    from scripts.release.pkg_checks import install

    commands = []

    def run(command, **_):
        commands.append(command)
        if "list" in command:
            return SimpleNamespace(stdout='[{"name":"audioanalysis"}]')
        return SimpleNamespace(stdout="pip 25.0.1 from environment\n")

    monkeypatch.setattr(install, "run", run)
    monkeypatch.setattr(install.sys, "platform", platform)
    assert install.check(tmp_path / filename, tmp_path, {"audioanalysis": "entry:main"}) == "25.0.1"
    envdir = tmp_path / ("wheel" if filename.endswith(".whl") else "sdist") / "venv"
    scripts = envdir / ("Scripts" if platform == "win32" else "bin")
    python = scripts / ("python.exe" if platform == "win32" else "python")
    launcher = scripts / ("audioanalysis.exe" if platform == "win32" else "audioanalysis")
    assert [str(launcher), "--help"] in commands
    assert any(command[:4] == [str(python), "-I", "-m", "pip"] for command in commands)
    assert commands[0][1:4] == ["-I", "-m", "venv"]


@pytest.mark.skipif(shutil.which("pwsh") is None, reason="PowerShell not installed")
@pytest.mark.parametrize("body,expected", [("function Broken {\n", 1), ("Write-Output 'OK'", 0)])
def test_powershell_parser_checks_syntax_without_execution(tmp_path, body, expected):
    script = tmp_path / "path with spaces.ps1"
    script.write_text(body, encoding="utf-8")
    manifest = tmp_path / "paths.json"
    manifest.write_text(json.dumps([str(script)]), encoding="utf-8")
    parser = Path(__file__).resolve().parents[2] / "scripts/release/check_powershell.ps1"
    result = subprocess.run(
        ["pwsh", "-NoProfile", "-NonInteractive", "-File", str(parser), "-Manifest", str(manifest)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == expected
    assert script.name in result.stdout
    assert "\nOK\n" not in result.stdout


def test_windows_bash_uses_git_instead_of_wsl_launcher(tmp_path, monkeypatch):
    from scripts.release import shell

    git = tmp_path / "Git/cmd/git.exe"
    bash = tmp_path / "Git/bin/bash.exe"
    bash.parent.mkdir(parents=True)
    bash.touch()
    monkeypatch.setattr(shell.sys, "platform", "win32")
    monkeypatch.setattr(
        shell.shutil, "which", lambda name: str(git) if name == "git" else "wsl-bash"
    )
    assert shell.bash_executable() == str(bash)

"""Run all local release checks, recording failures and missing prerequisites."""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ("git", "poetry", "bash", "rg", "shellcheck", "pwsh", "actionlint")


def prerequisites():
    errors = []
    if sys.version_info[:2] != (3, 12):
        errors.append("Python 3.12 is required")
    for tool in TOOLS:
        if shutil.which(tool) is None:
            errors.append(f"Missing required tool: {tool}")
    if not errors:
        result = subprocess.run(["poetry", "--version"], capture_output=True, text=True)
        if result.returncode or result.stdout.strip() != "Poetry (version 2.4.1)":
            errors.append("Poetry 2.4.1 is required")
    return errors


def run_step(name, command):
    print(f"\n==> {name}", flush=True)
    try:
        result = subprocess.run(command, cwd=ROOT, check=False)
        passed = result.returncode == 0
    except OSError as exc:
        print(str(exc), file=sys.stderr)
        passed = False
    print(f"{'PASS' if passed else 'FAIL'}: {name}", flush=True)
    return passed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    errors = prerequisites()
    if errors:
        print("\n".join(errors), file=sys.stderr)
        print("LOCAL CI FAILED: prerequisites incomplete", file=sys.stderr)
        return 1
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.release.shell import bash_executable

    bash = bash_executable()
    output = (
        args.output_dir.resolve()
        if args.output_dir
        else Path(tempfile.mkdtemp(prefix="audioanalysis-ci-"))
    )
    if output == ROOT or ROOT in output.parents or (output.exists() and any(output.iterdir())):
        parser.error("--output-dir must be an empty directory outside the checkout")
    output.mkdir(parents=True, exist_ok=True)
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    shells = [p for p in files if p.endswith(".sh")]
    powershell = [p for p in files if p.endswith(".ps1")]
    workflows = [p for p in files if p.startswith(".github/workflows/") and p.endswith(".yml")]
    if not shells or not powershell or not workflows:
        print("LOCAL CI FAILED: missing tracked scripts/workflows", file=sys.stderr)
        return 1
    os.environ["AUDIOANALYSIS_CI_PYTHON"] = Path(sys.executable).as_posix()
    os.environ["PYTHONUTF8"] = "1"
    manifest = output / "powershell.json"
    manifest.write_text(json.dumps(powershell), encoding="utf-8")
    steps = [
        ("Lock consistency", ["poetry", "check", "--lock", "--strict"]),
        ("Ruff", ["poetry", "run", "ruff", "check", "."]),
        (
            "Core interface types",
            ["poetry", "run", "mypy", "src/audioanalysis/core", "src/audioanalysis/bootstrap.py"],
        ),
        ("Tests", ["poetry", "run", "pytest", "-q"]),
        ("Tracked files", [bash, "scripts/release/check_tracked_files.sh"]),
        ("Forbidden content", [bash, "scripts/release/check_forbidden_strings.sh"]),
        ("Diff whitespace", ["git", "diff", "--check"]),
        *[("Bash: " + p, [bash, "-n", p]) for p in shells],
        ("ShellCheck", ["shellcheck", "--severity=warning", *shells]),
        (
            "PowerShell",
            [
                "pwsh",
                "-NoProfile",
                "-NonInteractive",
                "-File",
                "scripts/release/check_powershell.ps1",
                "-Manifest",
                str(manifest),
            ],
        ),
        ("Workflow actions", ["actionlint", *workflows]),
        (
            "Packages",
            [
                sys.executable,
                "scripts/release/check_pkg_termux.py",
                "--output-dir",
                str(output / "packages"),
            ],
        ),
    ]
    results = {}
    for label, command in steps:
        results[label] = "passed" if run_step(label, command) else "failed"
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "results": results,
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "working_tree_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
        ),
    }
    (output / "local-ci.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    passed = all(value == "passed" for value in results.values())
    print(f"Local CI {'passed' if passed else 'failed'}; reports: {output}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

"""Install candidates into independent clean environments."""

import json
import os
import sys
from pathlib import Path

from scripts.release.pkg_checks.build import ROOT, run


def environment_paths(envdir, platform=None):
    """Return the interpreter and console-script directory for a native venv."""
    windows = (platform or sys.platform) == "win32"
    scripts = envdir / ("Scripts" if windows else "bin")
    return scripts / ("python.exe" if windows else "python"), scripts


def console_path(scripts_dir, command, platform=None):
    suffix = ".exe" if (platform or sys.platform) == "win32" else ""
    return scripts_dir / (command + suffix)


def check(distribution, work, scripts, mac_version=None):
    work = work / ("wheel" if distribution.suffix == ".whl" else "sdist")
    work.mkdir()
    envdir = work / "venv"
    run([str(Path(sys.executable).resolve()), "-I", "-m", "venv", str(envdir)], cwd=work)
    python, scripts_dir = environment_paths(envdir)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONUTF8"] = "1"
    run([str(python), "-I", "-m", "pip", "install", "--upgrade", "pip>=26.2"], cwd=work, env=env)
    install = [str(python), "-I", "-m", "pip", "install", "--no-cache-dir"]
    if distribution.suffix != ".whl":
        install.append("--use-pep517")
    run(install + [str(distribution)], cwd=work, env=env)
    packages = json.loads(
        run([str(python), "-I", "-m", "pip", "list", "--format=json"], cwd=work, env=env).stdout
    )
    names = {package["name"].lower() for package in packages}
    assert not any(n == "openai" or n == "jiter" or "mlx" in n or "whisper" in n for n in names)
    run([str(python), "-I", "-m", "pip", "check"], cwd=work, env=env)
    for command in scripts:
        launcher = console_path(scripts_dir, command)
        run([str(launcher), "--help"], cwd=work, env=env)
    run(
        [str(python), "-I", str(ROOT / "scripts/release/pkg_checks/smoke.py"), str(envdir)],
        cwd=work,
        env=env,
    )
    run(
        [str(python), "-I", str(ROOT / "examples/offline-demo/run_demo.py"),
         "--output-dir", str(work / "offline-demo")],
        cwd=work, env=env,
    )
    if mac_version:
        run(install + ["mlx-whisper==" + mac_version], cwd=work, env=env)
        run([str(python), "-I", "-c", "import mlx_whisper"], cwd=work, env=env)
        run([str(python), "-I", "-m", "pip", "check"], cwd=work, env=env)
    return run([str(python), "-I", "-m", "pip", "--version"], cwd=work, env=env).stdout.split()[1]

"""Build and inspect both release distributions."""

import configparser
import email.parser
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

import tomllib
from scripts.release.shell import bash_executable

ROOT = Path(__file__).resolve().parents[3]


def run(args, cwd=ROOT, env=None):
    return subprocess.run(args, cwd=cwd, env=env, check=True, text=True, capture_output=True)


def package_source_paths(package_root: Path) -> set[str]:
    """List candidate package files, excluding local interpreter and Finder metadata."""
    return {
        path.relative_to(package_root.parent).as_posix()
        for path in package_root.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and not path.name.endswith(".pyc")
        and path.name != ".DS_Store"
    }


def inspect(output, work):
    run(["poetry", "build", "--output", str(output)])
    wheels = list(output.glob("*.whl"))
    sources = list(output.glob("*.tar.gz"))
    assert len(wheels) == len(sources) == 1
    wheel, source = wheels[0], sources[0]
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        for required in (
            "adapters/termux/upload.py",
            "adapters/termux/mailer.py",
            "prompts/reports.json",
        ):
            assert any(name.endswith(required) for name in names), required
        assert not any(name.startswith("scripts/termux/") for name in names)
        allowed = package_source_paths(ROOT / "src/audioanalysis")
        package_names = {n for n in names if n.startswith("audioanalysis/")}
        assert package_names == allowed, (package_names - allowed, allowed - package_names)
        assert all(n in allowed or ".dist-info/" in n for n in names)
        metadata = email.parser.BytesParser().parsebytes(
            archive.read(next(n for n in names if n.endswith(".dist-info/METADATA")))
        )
        entries = configparser.ConfigParser()
        entry_file = next(n for n in names if n.endswith("entry_points.txt"))
        entries.read_string(archive.read(entry_file).decode())
        assert dict(entries["console_scripts"]) == project["scripts"]
    env = dict(os.environ, AUDIOANALYSIS_CI_PYTHON=Path(sys.executable).as_posix())
    run(
        [
            bash_executable(),
            "scripts/release/check_forbidden_strings.sh",
            "--wheel",
            wheel.as_posix(),
        ],
        env=env,
    )
    with tarfile.open(source) as archive:
        members = archive.getmembers()
        for member in members:
            path = PurePosixPath(member.name)
            assert not path.is_absolute() and ".." not in path.parts, member.name
            assert member.isfile(), member.name
        roots = {PurePosixPath(m.name).parts[0] for m in members}
        assert len(roots) == 1
        prefix = next(iter(roots))
        paths = {str(PurePosixPath(m.name).relative_to(prefix)) for m in members}
        expected = {"src/" + n for n in allowed} | {
            "LICENSE",
            "README.md",
            "THIRD_PARTY_NOTICES.md",
            "docs/release/license-inventory.md",
            "pyproject.toml",
            "PKG-INFO",
        }
        assert paths == expected, (paths - expected, expected - paths)
        source_meta = email.parser.BytesParser().parsebytes(
            archive.extractfile(prefix + "/PKG-INFO").read()
        )
        archive.extractall(work, filter="data")
    for key in ("Name", "Version", "Requires-Python", "License-Expression", "License-File"):
        assert metadata.get_all(key) == source_meta.get_all(key), key
    assert sorted(metadata.get_all("Requires-Dist", [])) == sorted(
        source_meta.get_all("Requires-Dist", [])
    )
    script = (ROOT / "scripts/release/check_forbidden_strings.sh").read_text()
    pattern = next(line for line in script.splitlines() if line.startswith("pattern="))
    pattern = pattern.split("=", 1)[1].strip("'")
    scan = subprocess.run(
        [
            "rg",
            "--no-config",
            "-n",
            "-i",
            "--text",
            "--hidden",
            "--no-ignore",
            "--",
            pattern,
            str(work / prefix),
        ],
        capture_output=True,
    )
    assert scan.returncode == 1, "Forbidden content or scan failure in sdist"
    return wheel, source, project["scripts"]

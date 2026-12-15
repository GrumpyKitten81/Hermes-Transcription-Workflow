import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from scripts.release.shell import bash_executable

GATE = Path(__file__).resolve().parents[2] / "scripts/release/check_forbidden_strings.sh"
TERMS = [
    "".join(map(chr, chars))
    for chars in (
        (68, 97, 84, 101, 86),
        (79, 112, 79, 115),
        (65, 108, 101, 120, 97, 110, 100, 101, 114),
    )
]


def run(root, *args, settings=None, services=None):
    return subprocess.run(
        [
            bash_executable(),
            GATE.as_posix(),
            "--root",
            root.as_posix(),
            *[Path(a).as_posix() if isinstance(a, Path) else str(a) for a in args],
        ],
        capture_output=True,
        text=True,
        env=dict(os.environ, AUDIOANALYSIS_CI_PYTHON=Path(sys.executable).as_posix()),
    )


@pytest.fixture
def tree(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    return tmp_path


def test_clean(tree):
    assert run(tree).returncode == 0


@pytest.mark.parametrize("term", TERMS)
@pytest.mark.parametrize("directory", ["src", "tests"])
def test_forbidden_source(tree, term, directory):
    (tree / directory / "fixture.txt").write_text(term)
    assert run(tree).returncode == 2


def test_ignored_source(tree):
    (tree / ".gitignore").write_text("ignored.txt\n")
    (tree / "src/ignored.txt").write_text(TERMS[0])
    assert run(tree).returncode == 2


@pytest.mark.parametrize(
    "member", ["audioanalysis/prompts/example.json", "package.dist-info/METADATA"]
)
def test_wheel_content(tree, member):
    wheel = tree / "test.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(member, TERMS[1])
    assert run(tree, "--wheel", wheel).returncode == 2


@pytest.mark.parametrize(
    "member",
    [".private/prompts/config.json", "audioanalysis/prompts/config.local.json"],
)
def test_private_wheel_member(tree, member):
    wheel = tree / "test.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(member, "neutral")
    assert run(tree, "--wheel", wheel).returncode == 2


def test_invalid_wheel(tree):
    wheel = tree / "bad.whl"
    wheel.write_text("invalid")
    assert run(tree, "--wheel", wheel).returncode == 3


def test_missing_directory(tmp_path):
    assert run(tmp_path).returncode == 3


def test_missing_rg(tree):
    env = dict(os.environ, PATH="/nonexistent")
    result = subprocess.run(
        [bash_executable(), GATE.as_posix(), "--root", tree.as_posix()],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 3

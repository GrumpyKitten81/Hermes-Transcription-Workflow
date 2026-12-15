#!/usr/bin/env python3
"""Entry point for isolated release package checks."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.release.pkg_checks.build import ROOT, inspect, run  # noqa: E402
from scripts.release.pkg_checks.install import check  # noqa: E402

POETRY_VERSION = "2.4.1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--with-mac", action="store_true")
    args = parser.parse_args()
    if args.with_mac and (sys.platform != "darwin" or platform.machine() != "arm64"):
        parser.error("--with-mac requires macOS on arm64")
    if sys.version_info[:2] != (3, 12):
        parser.error("Python 3.12 is required")
    output = args.output_dir.resolve()
    if output == ROOT or ROOT in output.parents:
        parser.error("--output-dir must be outside the checkout")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--output-dir must be empty")
    assert run(["poetry", "--version"]).stdout.strip() == f"Poetry (version {POETRY_VERSION})"
    run(["poetry", "check", "--lock", "--strict"])
    commit = run(["git", "rev-parse", "HEAD"]).stdout.strip()
    dirty = bool(run(["git", "status", "--porcelain"]).stdout.strip())
    mac_version = None
    if args.with_mac:
        lock = tomllib.loads((ROOT / "poetry.lock").read_text())
        versions = {p["version"] for p in lock["package"] if p["name"] == "mlx-whisper"}
        assert len(versions) == 1
        mac_version = versions.pop()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rel09-") as temp:
        work = Path(temp)
        wheel, source, scripts = inspect(output, work)
        versions = {kind: check(dist, work, scripts, mac_version)
                    for kind, dist in (("wheel", wheel), ("sdist", source))}
    sums = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}"
            for path in (wheel, source)]
    (output / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    report = {"commit": commit, "working_tree_dirty": dirty, "poetry": POETRY_VERSION,
              "python": platform.python_version(),
              "pip": versions, "mlx_whisper": mac_version,
              "results": {"build_and_metadata": "passed", "forbidden_scan": "passed",
                          "isolated_install_and_smoke": "passed"}}
    (output / "rel09-checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Package checks passed")


if __name__ == "__main__":
    try:
        main()
    except (subprocess.CalledProcessError, AssertionError, OSError, ValueError) as exc:
        print(f"Package check failed: {exc}", file=sys.stderr)
        if isinstance(exc, subprocess.CalledProcessError):
            print(exc.stdout, exc.stderr, file=sys.stderr)
        sys.exit(1)

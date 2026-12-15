"""Schedule."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from audioanalysis.adapters.scheduler import LABEL, install
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def main(argv=None, *, settings: RuntimeSettings = DEFAULT_SETTINGS, services=None):
    parser = argparse.ArgumentParser(prog="audioanalysis schedule", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("install")
    create.add_argument("--config", required=True, type=Path)
    create.add_argument("--activate", action="store_true")
    commands.add_parser("status")
    commands.add_parser("uninstall")
    args = parser.parse_args(argv)
    if sys.platform != "darwin":
        raise ValueError("The launchd scheduler requires macOS")
    if args.action == "install":
        result = install(args.config, activate=args.activate, settings=settings)
    else:
        target = f"gui/{os.getuid()}/{LABEL}"
        checked = subprocess.run(
            ["launchctl", "print", target], capture_output=True, text=True, timeout=15
        )
        if args.action == "uninstall":
            if checked.returncode == 0:
                subprocess.run(["launchctl", "bootout", target], check=True, timeout=15)
            (Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist").unlink(missing_ok=True)
        result = {
            "installed": (Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist").is_file(),
            "active": checked.returncode == 0 and args.action != "uninstall",
        }
    print(json.dumps(result, indent=2))
    return 0

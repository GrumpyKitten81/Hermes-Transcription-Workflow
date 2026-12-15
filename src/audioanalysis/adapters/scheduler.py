"""Install an explicit macOS launchd schedule for the shared inbox service."""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from pathlib import Path

from audioanalysis.application.inbox import inbox_config
from audioanalysis.config.workflow import read_config
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

LABEL = "com.audioanalysis.inbox"


def calendar_intervals(data):
    section = data.get("schedule", {})
    if not isinstance(section, dict) or set(section) - {"hours", "weekdays"}:
        raise ValueError("schedule supports only hours and weekdays")
    hours = section.get("hours", list(range(9, 20)))
    weekdays = section.get("weekdays", [1, 2, 3, 4, 5])
    for values, maximum, name in ((hours, 23, "hours"), (weekdays, 6, "weekdays")):
        if (
            not isinstance(values, list)
            or not values
            or any(type(v) is not int or v < 0 or v > maximum for v in values)
        ):
            raise ValueError(f"Invalid schedule {name}")
    return [
        {"Weekday": day, "Hour": hour, "Minute": 0}
        for day in sorted(set(weekdays))
        for hour in sorted(set(hours))
    ]


def install(config_path: Path, *, activate=False, settings: RuntimeSettings = DEFAULT_SETTINGS):
    if sys.platform != "darwin":
        raise ValueError("The launchd scheduler requires macOS")
    path = config_path.expanduser().resolve()
    data, _ = read_config(path)
    for key in ("run_profile", "output_dir", "archive_dir"):
        if not data.get(key):
            raise ValueError(f"Scheduler requires explicit {key} in workflow config")
    config, _, state_dir, _, _ = inbox_config(path, settings=settings)
    if config.archive_dir is None or config.run_profile is None:
        raise ValueError("Scheduler requires an enabled archive and a run profile")
    if not config.run_profile.is_file():
        raise FileNotFoundError(config.run_profile)
    # sys.executable already belongs to the installed environment; Poetry is not involved.
    state_dir.mkdir(parents=True, exist_ok=True)
    plist = {
        "Label": LABEL,
        "ProgramArguments": [
            str(Path(sys.executable).absolute()),
            "-m",
            "audioanalysis.cli",
            "inbox",
            "run",
            "--config",
            str(path),
        ],
        "WorkingDirectory": str(path.parent),
        "RunAtLoad": False,
        "StartCalendarInterval": calendar_intervals(data),
        "StandardOutPath": str(state_dir / "schedule.stdout.log"),
        "StandardErrorPath": str(state_dir / "schedule.stderr.log"),
        "EnvironmentVariables": {"PYTHONUNBUFFERED": "1", "PATH": settings.get("PATH", "")},
    }
    destination = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".plist.tmp")
    temporary.write_bytes(plistlib.dumps(plist))
    os.replace(temporary, destination)
    if activate:
        domain = f"gui/{os.getuid()}"
        existing = subprocess.run(
            ["launchctl", "print", f"{domain}/{LABEL}"], capture_output=True, timeout=15
        )
        if existing.returncode == 0:
            subprocess.run(["launchctl", "bootout", f"{domain}/{LABEL}"], check=True, timeout=15)
        subprocess.run(["launchctl", "bootstrap", domain, str(destination)], check=True, timeout=15)
    return {"plist": str(destination), "activated": activate}

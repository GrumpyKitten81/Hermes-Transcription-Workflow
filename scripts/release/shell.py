"""Locate the native Bash used by release checks."""

import os
import shutil
import sys
from pathlib import Path


def bash_executable():
    """Use Git Bash on Windows; the system bash launcher may point to absent WSL."""
    if sys.platform == "win32":
        git = shutil.which("git")
        candidates = [Path(git).parent.parent / "bin/bash.exe"] if git else []
        candidates += [
            Path(os.environ.get(key, "C:/Program Files")) / "Git/bin/bash.exe"
            for key in ("ProgramFiles", "ProgramW6432")
        ]
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
        raise FileNotFoundError("Git Bash is required on Windows")
    bash = shutil.which("bash")
    if bash is None:
        raise FileNotFoundError("Bash is required")
    return bash

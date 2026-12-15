"""Locate packaged defaults independently of the importing module."""

from importlib.resources import files
from pathlib import Path


def resource_root() -> Path:
    # Wheels and sdists are installed as directories by the supported installers.
    return Path(str(files("audioanalysis").joinpath("prompts")))

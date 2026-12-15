"""Inbox."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from audioanalysis.application.inbox import run_inbox
from audioanalysis.core.ports import DEFAULT_SERVICES, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def main(
    argv=None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
):
    parser = argparse.ArgumentParser(prog="audioanalysis inbox", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    result = run_inbox(args.config, settings=settings, services=services)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "completed" else 1

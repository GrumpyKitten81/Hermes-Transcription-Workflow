"""Jobs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from audioanalysis.application.jobs import cancel, start, status
from audioanalysis.core.ports import DEFAULT_SERVICES, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def main(
    argv=None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
):
    from audioanalysis.cli import run_parser

    parser = argparse.ArgumentParser(prog="audioanalysis job", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    launch = sub.add_parser("start", parents=[run_parser()], add_help=False)
    launch.add_argument("--timeout", type=float, default=86400)
    for action in ("status", "cancel"):
        sub.add_parser(action).add_argument("state_file", type=Path)
    args = parser.parse_args(argv)
    result = (
        start(args, settings=settings, services=services)
        if args.action == "start"
        else (
            cancel(args.state_file, settings=settings, services=services)
            if args.action == "cancel"
            else status(args.state_file, settings=settings, services=services)
        )
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if result["status"] in {"failed", "unknown"} else 0

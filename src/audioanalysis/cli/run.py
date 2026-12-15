"""Run."""

from __future__ import annotations

import json
from pathlib import Path

from audioanalysis.application.batch import run_batch
from audioanalysis.config.workflow import resolve_config
from audioanalysis.core.ports import DEFAULT_SERVICES, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def run_cli(
    argv=None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> int:
    from audioanalysis.cli import run_parser

    args = run_parser().parse_args(argv)
    config = resolve_config(args, settings=settings)
    result = run_batch(
        [Path(p) for p in args.audio_paths],
        config,
        overrides=args.model_slot,
        input_root=Path(args.input_root).resolve() if args.input_root else None,
        settings=settings,
        services=services,
    )
    print(json.dumps(result, indent=2, default=str, ensure_ascii=False))
    return 0 if result["status"] == "completed" else 1

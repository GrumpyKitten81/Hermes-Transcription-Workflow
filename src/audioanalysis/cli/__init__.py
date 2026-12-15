"""The single installed command. Import optional integrations only when selected."""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path

from audioanalysis.config.environment import capture_settings, load_environment, redact_secrets
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

COMMANDS = {
    "transcribe": "cli.transcribe",
    "run": "cli.run",
    "doctor": "application.batch",
    "resume": "application.resume",
    "tag": "application.resume",
    "delivery": "cli.delivery",
    "index": "cli.index",
    "archive": "cli.archive",
    "output": "cli.reorganize",
    "watch": "adapters.termux",
    "job": "cli.jobs",
    "inbox": "cli.inbox",
    "schedule": "cli.schedule",
}


def workflow_options(parser):
    parser.add_argument("--config", help="Workflow JSON; paths inside it are config-relative")
    for key in (
        "output-dir",
        "temp-dir",
        "archive-dir",
        "delivery-dir",
        "run-profile",
        "context",
        "evaluations-config",
    ):
        parser.add_argument("--" + key)
    parser.add_argument("--language", type=str.upper, choices=["AUTO", "DE", "EN", "ES"])
    parser.add_argument("--parallel-jobs", type=int)
    parser.add_argument("--model-slot", action="append", default=[], metavar="STEP=SLOT")
    for key in ("analysis", "requirements", "topic-classification", "tagging"):
        parser.add_argument("--" + key, action=argparse.BooleanOptionalAction, default=None)


def run_parser(*, inputs=True, prog="audioanalysis run"):
    parser = argparse.ArgumentParser(prog=prog, description="Process audio with local ASR and LLMs")
    workflow_options(parser)
    if inputs:
        parser.add_argument("audio_paths", nargs="+", help="Audio files, folders or ZIPs")
        parser.add_argument("--input-root", help="Override root for mirrored output paths")
    return parser


def _dispatch(argv, *, settings: RuntimeSettings = DEFAULT_SETTINGS, services=None):
    if not argv or argv[0] in {"-h", "--help"}:
        parser = argparse.ArgumentParser(prog="audioanalysis", description=__doc__)
        parser.add_argument("command", choices=list(COMMANDS), nargs="?")
        parser.print_help()
        return 0
    command, *rest = argv
    if command not in COMMANDS:
        argparse.ArgumentParser(prog="audioanalysis").error(f"Unknown command: {command}")
    module_name = COMMANDS[command]
    if command in {"archive", "output", "watch"}:
        choices = {
            "archive": {"migrate": "cli.archive"},
            "output": {
                "reorganize": "cli.reorganize",
                "sort": "cli.sort",
            },
            "watch": {"upload": "adapters.termux.upload", "analysis": "adapters.termux.analysis"},
        }[command]
        if not rest or rest[0] in {"-h", "--help"}:
            print(f"usage: audioanalysis {command} {{{','.join(choices)}}} ...")
            return 0
        sub, *rest = rest
        if sub not in choices:
            argparse.ArgumentParser(prog=f"audioanalysis {command}").error(
                f"Unknown command: {sub}"
            )
        module_name = choices[sub]
    module = importlib.import_module("audioanalysis." + module_name)
    if command == "run":
        return module.run_cli(rest, settings=settings, services=services)
    if command == "doctor":
        from audioanalysis.config.workflow import resolve_config

        args = run_parser(inputs=False, prog="audioanalysis doctor").parse_args(rest)
        print(
            json.dumps(
                module.doctor(
                    resolve_config(args, settings=settings),
                    args.model_slot,
                    settings=settings,
                    services=services,
                ),
                indent=2,
            )
        )
        return 0
    if command == "resume":
        from audioanalysis.config.workflow import resolve_config

        parser = run_parser(inputs=False, prog="audioanalysis resume")
        parser.add_argument("run_dir", type=Path)
        parser.add_argument(
            "--steps",
            nargs="+",
            metavar="EVALUATION",
            required=True,
            help="correction or evaluation IDs; recomputes dependencies",
        )
        parser.add_argument("--context-id")
        args = parser.parse_args(rest)
        result = module.resume_run(
            args.run_dir,
            resolve_config(args, settings=settings),
            steps=args.steps,
            context_id=args.context_id,
            overrides=args.model_slot,
            settings=settings,
            services=services,
        )
        print(json.dumps(result, indent=2, default=str))
        return 0 if result["status"] == "completed" else 1
    if command == "tag":
        from audioanalysis.config.workflow import resolve_config

        parser = run_parser(inputs=False, prog="audioanalysis tag")
        parser.add_argument("run_dirs", nargs="+", type=Path)
        args = parser.parse_args(rest)
        config = resolve_config(args, settings=settings)
        results = [
            module.resume_run(
                run,
                config,
                steps=["tagging"],
                overrides=args.model_slot,
                settings=settings,
                services=services,
            )
            for run in args.run_dirs
        ]
        print(json.dumps(results, indent=2, default=str))
        return 0 if all(r["status"] == "completed" for r in results) else 1
    return module.main(rest, settings=settings, services=services)


def main(argv=None, *, settings: RuntimeSettings | None = None, services=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if settings is None:
        load_environment(termux=argv[:1] == ["watch"])
        settings = capture_settings()
    if services is None:
        from audioanalysis.bootstrap import build_services

        services = build_services()
    try:
        return _dispatch(argv, settings=settings, services=services)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        print("Error: " + redact_secrets(str(exc), settings=settings), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

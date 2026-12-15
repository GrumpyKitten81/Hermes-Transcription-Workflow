"""Sort."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from audioanalysis.adapters.storage.sorting import (
    FOLDER_CLASSIFICATION_FILENAME,
    copy_run,
    discover_runs,
    resolve_target_folders,
)
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def main(
    argv: list[str] | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS, services=None
) -> int:
    parser = argparse.ArgumentParser(
        description="Sort pipeline runs into destination folders using folder_classification.json."
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        default=settings.get("OUTPUT_DIR", "./output"),
        help="Pipeline output directory (default: OUTPUT_DIR)",
    )
    parser.add_argument(
        "--target-root",
        required=True,
        help="Root directory on the destination system (e.g. D:/Transkripte)",
    )
    parser.add_argument(
        "--multi",
        action="store_true",
        help="File all candidates above the candidate threshold (copies).",
    )
    parser.add_argument(
        "--move",
        action="store_true",
        help="Move runs instead of copying (only with one destination folder per run).",
    )
    parser.add_argument("--apply", action="store_true", help="Apply changes (default: preview)")
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    target_root = Path(args.target_root)
    if not output_dir.is_dir():
        print(f"ERROR: output dir not found: {output_dir}", file=sys.stderr)
        return 1

    runs = discover_runs(output_dir)
    if not runs:
        print(f"No runs with {FOLDER_CLASSIFICATION_FILENAME} under {output_dir}")
        return 0

    planned = 0
    for run_dir in runs:
        classification_path = run_dir / FOLDER_CLASSIFICATION_FILENAME
        classification = json.loads(classification_path.read_text(encoding="utf-8"))
        folders = resolve_target_folders(classification, multi=args.multi)
        if args.move and len(folders) != 1:
            print(
                f"SKIP move {run_dir.name}: multiple destination folders "
                f"({', '.join(folders)}); use --multi without --move",
                file=sys.stderr,
            )
            continue

        for folder in folders:
            planned += 1
            destination_parent = target_root / folder
            if not args.apply:
                print(f"[dry-run] {run_dir} -> {destination_parent / run_dir.name}")
                continue
            destination = copy_run(
                run_dir, target_root, folder, move=args.move and len(folders) == 1
            )
            action = "Moved" if args.move and len(folders) == 1 else "Copied"
            print(f"{action}: {run_dir} -> {destination}")

    if not args.apply:
        print(f"Planned: {planned} placement(s) from {len(runs)} run(s)")
    else:
        print(f"Done: {planned} placement(s) from {len(runs)} run(s)")
    return 0

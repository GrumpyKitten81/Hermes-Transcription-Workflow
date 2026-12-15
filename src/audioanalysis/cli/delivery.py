"""Delivery."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from audioanalysis.adapters.storage.delivery import (
    ARCHIVE_DIR_ENV,
    DEFAULT_DELIVERY_ARTIFACTS,
    _normalize_since,
    build_delivery_zip,
    build_recording_zips,
    default_delivery_zip_path,
    resolve_archive_dir,
)
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a delivery zip from completed pipeline run artifacts."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Pipeline output directory to scan for completed runs.",
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=None,
        help="Destination zip path. Defaults to OUTPUT_DIR/delivery_{input}_{timestamp}.zip",
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=None,
        help="Input folder name used in the default zip filename.",
    )
    parser.add_argument(
        "--since",
        type=str,
        default=None,
        help="Only include runs modified at or after this UTC timestamp (ISO-8601).",
    )
    parser.add_argument(
        "--since-epoch",
        type=int,
        default=None,
        help="Only include runs modified at or after this Unix epoch (seconds).",
    )
    parser.add_argument(
        "--artifact",
        action="append",
        dest="artifacts",
        default=None,
        help="Artifact filename to include (repeatable). Defaults to the Windows delivery set.",
    )
    parser.add_argument(
        "--origin-platform",
        type=str,
        default=None,
        help="Platform label for delivery_info.txt (for example: windows, macos).",
    )
    parser.add_argument(
        "--per-recording",
        action="store_true",
        help=("One zip per recording into ARCHIVE_DIR/YYYY/MM/DD/ " "instead of one batch zip."),
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help=f"Archive root for --per-recording (default: ${ARCHIVE_DIR_ENV}).",
    )
    parser.add_argument(
        "--origin-script",
        type=str,
        default=None,
        help="Script path recorded in delivery_info.txt.",
    )
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS, services=None
) -> int:
    args = parse_args(argv)
    output_dir = args.output_dir
    if args.per_recording:
        return _main_per_recording(args, settings=settings)
    zip_path = args.zip_path
    if zip_path is None:
        input_root = args.input_root or output_dir
        zip_path = default_delivery_zip_path(output_dir, input_root)

    artifacts = tuple(args.artifacts) if args.artifacts else DEFAULT_DELIVERY_ARTIFACTS
    since = _parse_since(args)
    input_root = args.input_root
    created = build_delivery_zip(
        output_dir,
        zip_path,
        since=since,
        artifacts=artifacts,
        origin_platform=args.origin_platform,
        input_root=input_root,
        origin_script=args.origin_script,
    )
    if created is None:
        if since is not None:
            print(
                f"Delivery: no completed runs found since {since.isoformat()}.",
                file=sys.stderr,
            )
        else:
            print("Delivery: no completed runs found.", file=sys.stderr)
        return 1

    print(f"Delivery zip: {created}")
    return 0


def _parse_since(args: argparse.Namespace) -> datetime | None:
    if args.since_epoch is not None:
        return datetime.fromtimestamp(args.since_epoch, tz=timezone.utc)
    if args.since:
        normalized = args.since.replace("Z", "+00:00")
        parsed = datetime.fromisoformat(normalized)
        return _normalize_since(parsed)
    return None


def _main_per_recording(
    args: argparse.Namespace, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> int:
    archive_dir = resolve_archive_dir(args.archive_dir, settings=settings)
    if archive_dir is None:
        print(
            f"Delivery: --archive-dir or {ARCHIVE_DIR_ENV} is required for --per-recording.",
            file=sys.stderr,
        )
        return 2
    artifacts = tuple(args.artifacts) if args.artifacts else DEFAULT_DELIVERY_ARTIFACTS
    since = _parse_since(args)
    created = build_recording_zips(
        args.output_dir,
        archive_dir,
        since=since,
        artifacts=artifacts,
        origin_platform=args.origin_platform,
        origin_script=args.origin_script,
    )
    if not created:
        print("Delivery: no completed runs found.", file=sys.stderr)
        return 1
    for path in created:
        print(f"Recording zip: {path}")
    return 0

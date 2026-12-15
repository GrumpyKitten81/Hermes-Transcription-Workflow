"""Index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from audioanalysis.adapters.storage.catalog import build_index
from audioanalysis.adapters.storage.delivery import (
    ARCHIVE_DIR_ENV,
    resolve_archive_dir,
)
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Baut transcripts_index.csv/.jsonl aus den Aufnahme-ZIPs im Archiv neu auf.")
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help=f"Archiv-Wurzel mit YYYY/MM/DD/*.zip (default: ${ARCHIVE_DIR_ENV}).",
    )
    parser.add_argument(
        "--extra-root",
        type=Path,
        action="append",
        default=None,
        help="Weitere Archiv-Wurzel (z. B. Google-Drive-Spiegel); wiederholbar.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help="Zielordner für die Index-Dateien (default: Archiv-Wurzel).",
    )
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS, services=None
) -> int:
    args = parse_args(argv)
    archive_dir = resolve_archive_dir(args.archive_dir, settings=settings)
    if archive_dir is None:
        print(f"Error: --archive-dir oder {ARCHIVE_DIR_ENV} erforderlich.", file=sys.stderr)
        return 2
    if not archive_dir.is_dir():
        print(f"Error: Archiv-Ordner nicht gefunden: {archive_dir}", file=sys.stderr)
        return 1
    csv_path, jsonl_path, count = build_index(
        archive_dir,
        extra_roots=args.extra_root,
        index_dir=args.index_dir,
    )
    print(f"Index: {csv_path} ({count} Aufnahmen)")
    print(f"Index: {jsonl_path}")
    return 0

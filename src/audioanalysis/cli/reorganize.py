"""Reorganize."""

from __future__ import annotations

import argparse
from pathlib import Path

from audioanalysis.adapters.storage.layout import reorganize_legacy_output
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def main(
    argv: list[str] | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS, services=None
) -> int:
    parser = argparse.ArgumentParser(
        description="Organisiert flache Pipeline-Ergebnisse in Unterordner pro Aufnahme/Lauf."
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        default=settings.get("OUTPUT_DIR", "./output"),
        help="Ergebnisordner (default: OUTPUT_DIR oder ./output)",
    )
    parser.add_argument("--apply", action="store_true", help="Apply changes (default: preview)")
    args = parser.parse_args(argv)

    output_root = Path(args.output_dir)
    moved = reorganize_legacy_output(output_root, dry_run=not args.apply)
    action = "Geplant" if not args.apply else "Organisiert"
    print(f"{action}: {len(moved)} Artefakte unter {output_root}")
    return 0

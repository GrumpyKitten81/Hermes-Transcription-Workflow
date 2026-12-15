"""Archive."""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from audioanalysis.adapters.storage.catalog import build_index
from audioanalysis.adapters.storage.delivery import (
    build_recording_zip,
    recording_zip_name,
    resolve_archive_dir,
)
from audioanalysis.adapters.storage.migration import (
    LEGACY_BACKUP_DIR,
    LegacyRun,
    _quality,
    collect_runs,
)
from audioanalysis.core.ports import DEFAULT_SERVICES, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sources", nargs="+", type=Path, help="Legacy folders or batch ZIPs")
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="Archive root (default: $AUDIOANALYSIS_ARCHIVE_DIR)",
    )
    parser.add_argument("--apply", action="store_true", help="Write changes (otherwise preview)")
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing recording ZIPs"
    )
    parser.add_argument(
        "--tag",
        action="store_true",
        help="Generate missing tags.json with an LLM (same run profile as the pipeline)",
    )
    parser.add_argument("--run-profile", type=Path, default=None, help="Run profile for --tag")
    parser.add_argument(
        "--move-legacy",
        action="store_true",
        help=f"Move legacy folders/ZIPs to <archive>/{LEGACY_BACKUP_DIR}/ after success",
    )
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> int:
    args = parse_args(argv)
    archive_dir = resolve_archive_dir(args.archive_dir, settings=settings)
    if archive_dir is None:
        print("Error: --archive-dir or AUDIOANALYSIS_ARCHIVE_DIR is required.", file=sys.stderr)
        return 2
    archive_dir = archive_dir.expanduser().resolve()

    model_manager = None
    if args.tag and args.apply:
        from audioanalysis.application.tagging import create_model_router

        model_manager = create_model_router(args.run_profile, settings=settings, services=services)

    with tempfile.TemporaryDirectory(prefix="archive-migrate-") as tmp:
        runs = collect_runs(args.sources, archive_dir, Path(tmp))
        planned: dict[str, LegacyRun] = {}
        legacy_keys: dict[Path, set[str]] = {}
        for run in runs:
            year, month, day, name = recording_zip_name(run.run_dir)
            key = f"{year}/{month}/{day}/{name}"
            legacy_keys.setdefault(run.legacy_item, set()).add(key)
            if key not in planned or _quality(run) > _quality(planned[key]):
                planned[key] = run

        written = skipped = failed = 0
        for key, run in sorted(planned.items()):
            target = archive_dir / key
            exists = target.is_file()
            action = "skip (exists)" if exists and not args.overwrite else "write"
            print(f"[{action}] {key}  <-  {run.source}")
            if action != "write":
                skipped += 1
                continue
            if not args.apply:
                continue
            if args.tag and not (run.run_dir / "tags.json").is_file():
                from audioanalysis.application.tagging import tag_run_dir

                try:
                    tag_run_dir(
                        run.run_dir,
                        model_manager=model_manager,
                        settings=settings,
                        services=services,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"  WARN: tagging failed: {exc}", file=sys.stderr)
            try:
                build_recording_zip(
                    run.run_dir,
                    archive_dir,
                    origin_script="audioanalysis archive migrate",
                )
                written += 1
            except OSError as exc:
                failed += 1
                print(f"  ERROR: {exc}", file=sys.stderr)

    print(
        f"\n{len(runs)} runs found, {len(planned)} unique recordings; "
        f"written={written} skipped={skipped} errors={failed}"
    )
    if not args.apply:
        print("Dry run: nothing written. Use --apply to write.")
        return 0

    csv_path, _, count = build_index(archive_dir)
    print(f"Index: {csv_path} ({count} recordings)")

    if args.move_legacy and failed == 0:
        backup = archive_dir / LEGACY_BACKUP_DIR
        for item, keys in sorted(legacy_keys.items()):
            # move only when every recording of this folder/batch zip is now archived
            if not item.exists() or not all((archive_dir / key).is_file() for key in keys):
                continue
            try:
                relative = item.relative_to(archive_dir)
            except ValueError:
                relative = Path(item.name)
            destination = backup / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(item), str(destination))
            print(f"Legacy moved: {item} -> {destination}")
    return 1 if failed else 0

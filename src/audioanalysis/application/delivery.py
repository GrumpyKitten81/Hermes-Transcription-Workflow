"""Delivery."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from audioanalysis.config.workflow import WorkflowConfig
from audioanalysis.core.ports import DEFAULT_SERVICES, Services


def deliver_runs(
    run_dirs: list[Path],
    config: WorkflowConfig,
    operation_id: str,
    *,
    services: Services = DEFAULT_SERVICES,
) -> dict:
    """Deliver only explicitly identified run folders, never a timestamp search."""
    if not run_dirs:
        return {"recordings": [], "batch_zip": None}
    batch = services.storage.build_delivery_zip(
        config.output_dir,
        config.output_dir / f"delivery_{operation_id}.zip",
        run_dirs=run_dirs,
        origin_script="audioanalysis run",
    )
    if batch is None:
        raise RuntimeError("No delivery ZIP produced")
    recordings = []
    if config.archive_dir is not None:
        # Serialize recording replacement plus index publication across different batches.
        with services.storage.file_lock(config.archive_dir / ".archive.lock"):
            for run in run_dirs:
                recordings.append(services.storage.build_recording_zip(run, config.archive_dir))
            services.storage.build_index(config.archive_dir)
    if config.delivery_dir is not None:
        config.delivery_dir.mkdir(parents=True, exist_ok=True)
        destination = config.delivery_dir / batch.name
        if destination.resolve() != batch.resolve():
            temporary = destination.with_suffix(".zip.tmp")
            try:
                shutil.copy2(batch, temporary)
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
    return {"recordings": recordings, "batch_zip": batch}

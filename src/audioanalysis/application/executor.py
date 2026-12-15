"""
Thread execution for recordings with provider resource locks.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, TypeVar

from audioanalysis.core.models import RunProfile
from audioanalysis.core.ports import DEFAULT_SERVICES, ModelRouter, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

T = TypeVar("T")


def dominant_slot_id(profile: RunProfile, step: str = "correct_transcript") -> str:
    """Return the slot used for the longest-running LLM step in a typical run."""
    return profile.resolve_step(step)


def configured_parallel_jobs(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    configured = settings.get("AUDIOANALYSIS_PARALLEL_JOBS", "1").strip()
    try:
        value = int(configured)
    except ValueError:
        return 1
    return max(1, value)


class PipelineJobExecutor:
    """Run recordings concurrently; routers serialize shared endpoint/model resources."""

    def __init__(
        self,
        profile: RunProfile,
        *,
        parallel_jobs: int | None = None,
        dominant_step: str = "correct_transcript",
        settings: RuntimeSettings = DEFAULT_SETTINGS,
        services: Services = DEFAULT_SERVICES,
    ) -> None:
        self.services = services
        self.settings = settings
        self._profile = profile
        self._parallel_jobs = (
            parallel_jobs
            if parallel_jobs is not None
            else configured_parallel_jobs(settings=self.settings)
        )
        self._dominant_step = dominant_step
        self._executor = ThreadPoolExecutor(max_workers=self._parallel_jobs)

    @property
    def parallel_jobs(self) -> int:
        return self._parallel_jobs

    def create_manager(self) -> ModelRouter:
        return self.services.text.create_router(self._profile, settings=self.settings)

    def submit(
        self,
        fn: Callable[..., T],
        /,
        *args,
        dominant_slot: str | None = None,
        **kwargs,
    ) -> Future[T]:
        slot_id = dominant_slot or dominant_slot_id(self._profile, self._dominant_step)
        if slot_id not in self._profile.models:
            raise KeyError(f"Unknown dominant slot '{slot_id}'.")

        return self._executor.submit(fn, *args, **kwargs)

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)

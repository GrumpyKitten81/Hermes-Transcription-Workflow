from __future__ import annotations

import threading

from audioanalysis.application.executor import PipelineJobExecutor, dominant_slot_id
from audioanalysis.bootstrap import build_services
from audioanalysis.config.environment import capture_settings
from audioanalysis.config.profiles import DEFAULT_RUN_PROFILE_PATH, load_run_profile


def test_dominant_slot_uses_correction_step() -> None:
    profile = load_run_profile(DEFAULT_RUN_PROFILE_PATH, settings=capture_settings())
    assert dominant_slot_id(profile) == profile.steps["correct_transcript"]


def test_executor_runs_submitted_jobs() -> None:
    profile = load_run_profile(DEFAULT_RUN_PROFILE_PATH, settings=capture_settings())
    executor = PipelineJobExecutor(
        profile, parallel_jobs=2, settings=capture_settings(), services=build_services()
    )
    results: list[int] = []
    lock = threading.Lock()

    def add(value: int, *, settings=None, services=None) -> int:
        with lock:
            results.append(value)
        return value

    futures = [executor.submit(add, index) for index in range(3)]
    assert [future.result() for future in futures] == [0, 1, 2]
    executor.shutdown()

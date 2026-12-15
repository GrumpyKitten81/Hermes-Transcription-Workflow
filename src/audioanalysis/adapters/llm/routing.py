"""
Resolve profile slots and readiness for supported text-generation providers.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Any

from audioanalysis.adapters.llm.preflight import (
    ensure_lm_studio_ready_for_config,
    ensure_openai_compatible_ready_for_config,
    should_run_worker_probe,
)
from audioanalysis.adapters.llm.readiness import ensure_worker_ready
from audioanalysis.core.llm import LocalModelError
from audioanalysis.core.models import LlmModelConfig, RunProfile
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.infrastructure.model_locks import ModelRequestLock, model_lock_path


class ProfileModelRouter:
    """Resolve step → model slot, ensure provider readiness and track usage."""

    def __init__(
        self,
        profile: RunProfile,
        *,
        slot_locks: dict[str, ModelRequestLock] | None = None,
        settings: RuntimeSettings = DEFAULT_SETTINGS,
    ) -> None:
        self.settings = settings
        self._profile = profile
        self._slot_locks = (
            slot_locks
            if slot_locks is not None
            else {
                slot_id: ModelRequestLock(
                    path=model_lock_path(config.base_url, config.model, settings=self.settings)
                )
                for slot_id, config in profile.models.items()
            }
        )
        self._lock = threading.Lock()
        self._ready_cache: dict[str, LlmModelConfig] = {}
        self._models_used: dict[str, dict[str, Any]] = {}

    @property
    def profile(self) -> RunProfile:
        return self._profile

    @property
    def models_used(self) -> dict[str, dict[str, Any]]:
        return dict(self._models_used)

    def slot_config(self, slot_id: str) -> LlmModelConfig:
        if slot_id not in self._profile.models:
            raise KeyError(f"Unknown model slot '{slot_id}'.")
        return self._profile.models[slot_id]

    def ensure_ready(self, slot_id: str) -> LlmModelConfig:
        with self._lock:
            if slot_id in self._ready_cache:
                return self._ready_cache[slot_id]
            with self._slot_locks[slot_id]:
                config = self.slot_config(slot_id)
                if config.device == "strata" or self._profile.provider == "openai_compatible":
                    context_length = ensure_openai_compatible_ready_for_config(
                        config, settings=self.settings
                    )
                elif self._profile.provider == "lm_studio":
                    context_length = ensure_lm_studio_ready_for_config(
                        config, settings=self.settings
                    )
                else:
                    raise LocalModelError(f"Unsupported model provider: {self._profile.provider}")
                resolved = config.with_effective_context(context_length)
                if should_run_worker_probe(settings=self.settings):
                    ensure_worker_ready(resolved, settings=self.settings)
                self._ready_cache[slot_id] = resolved
                return resolved

    def model_for_step(self, step: str) -> LlmModelConfig:
        slot_id = self._profile.resolve_step(step)
        config = self.ensure_ready(slot_id)
        self._models_used[step] = config.to_meta_dict()
        return replace(config, request_lock=self._slot_locks.get(slot_id))

    def preflight_steps(self, step_names: tuple[str, ...] | list[str]) -> dict[str, LlmModelConfig]:
        ready: dict[str, LlmModelConfig] = {}
        used_slots: set[str] = set()
        for step in step_names:
            slot_id = self._profile.resolve_step(step)
            if slot_id not in self._profile.models:
                raise KeyError(f"Unknown model slot {slot_id!r} for step {step!r}")
            used_slots.add(slot_id)
        for slot_id in sorted(used_slots):
            ready[slot_id] = self.ensure_ready(slot_id)
        return ready

    def preflight_all(self) -> dict[str, LlmModelConfig]:
        return self.preflight_steps(tuple(self._profile.steps.keys()))

    def ready_slots(self) -> dict[str, LlmModelConfig]:
        return dict(self._ready_cache)

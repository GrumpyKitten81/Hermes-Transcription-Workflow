"""Per-run execution report collection for audioanalysis run."""

from __future__ import annotations

import json
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from audioanalysis.config.profiles import resolve_run_profile_path
from audioanalysis.config.routing import profile_summary
from audioanalysis.core.diagnostics import redact_values
from audioanalysis.core.models import RunProfile
from audioanalysis.core.ports import ModelRouter
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.core.settings_flags import setting_flag
from audioanalysis.core.transcript import TranscriptRejectedError

REPORT_VERSION = 1

REPORT_ENV_KEYS: tuple[str, ...] = (
    "PIPELINE_ANALYSIS_ENABLED",
    "PIPELINE_REQUIREMENTS_ENABLED",
    "PIPELINE_FOLDER_CLASSIFICATION_ENABLED",
    "PIPELINE_TOPIC_CLASSIFICATION_ENABLED",
    "LOCAL_MODEL_TEMPERATURE",
    "TRANSCRIPT_CORRECTION_CHUNK_CHARS",
    "ANALYSIS_CHUNK_CHARS",
    "REQUIREMENTS_CHUNK_CHARS",
    "CHUNK_PROMPT_OVERHEAD_TOKENS",
    "CHUNK_CHARS_PER_TOKEN",
    "CHUNK_INPUT_FRACTION",
    "CHUNK_CORRECTION_OUTPUT_FRACTION",
    "CHUNK_REQUIREMENTS_OUTPUT_FRACTION",
    "CHUNK_ANALYSIS_OUTPUT_FRACTION",
    "ANALYSIS_PROMPT_OVERHEAD_TOKENS",
    "ANALYSIS_MAX_CHUNKS",
    "REQUIREMENTS_MAX_CHUNKS",
    "TRANSCRIPT_CORRECTION_MAX_CHUNKS",
    "LOCAL_CHUNK_DURATION_MINUTES",
    "OVERLAP_MINUTES",
    "LOCAL_MAX_DURATION_SECONDS",
    "AUDIOANALYSIS_PARALLEL_JOBS",
    "LOCAL_ASR_ENGINE",
    "RUN_PROFILE_PATH",
    "AUDIOANALYSIS_EVALUATIONS_CONFIG",
)

OPERATION_TO_STEP: dict[str, str] = {
    "classify_context": "correct_transcript",
    "correct_transcript": "correct_transcript",
    "infer_recording_label": "infer_label",
    "analyze_transcript": "analyze_transcript",
    "classify_requirement_topics": "classify_requirement_topics",
    "classify_transcript_folders": "classify_transcript_folders",
    "tag_transcript": "tag_transcript",
    "extract_requirements": "extract_requirements",
    "repair_llm_json": "extract_requirements",
}


def operation_to_step(operation: str) -> str:
    return OPERATION_TO_STEP.get(operation, operation)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _isoformat(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _round_seconds(value: float) -> float:
    return round(value, 3)


def collect_report_settings(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> dict[str, str]:
    env: dict[str, str] = {}
    for key in REPORT_ENV_KEYS:
        value = settings.get(key)
        if value is not None and value != "":
            env[key] = value
    return env


def build_chunk_chars_snapshot(
    profile: RunProfile,
    manager: ModelRouter | None,
) -> dict[str, int | None]:
    chunk_chars: dict[str, int | None] = {
        "correction": None,
        "analysis": None,
        "requirements": None,
    }
    ready = manager.ready_slots() if manager is not None else {}
    for step_name, key in (
        ("correct_transcript", "correction"),
        ("analyze_transcript", "analysis"),
        ("extract_requirements", "requirements"),
    ):
        try:
            slot_id = profile.resolve_step(step_name)
            config = ready.get(slot_id) or profile.model_for_step(step_name)
            if key == "correction":
                chunk_chars[key] = config.correction_chunk_chars()
            elif key == "analysis":
                chunk_chars[key] = config.analysis_chunk_chars()
            else:
                chunk_chars[key] = config.requirements_chunk_chars()
        except (KeyError, ValueError):
            continue
    return chunk_chars


def build_profile_snapshot(
    profile: RunProfile,
    manager: ModelRouter | None,
    *,
    profile_overrides: list[str] | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> dict[str, Any]:
    summary = profile_summary(profile, manager)
    return {
        "path": str(resolve_run_profile_path(settings=settings) or ""),
        "version": summary["version"],
        "provider": summary["provider"],
        "asr_engine": summary["asr_engine"],
        "step_slots": summary["steps"],
        "models": summary["models"],
        "overrides": list(profile_overrides or []),
    }


def build_config_snapshot(
    profile: RunProfile,
    manager: ModelRouter | None,
    *,
    parallel_jobs: int = 1,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> dict[str, Any]:
    return {
        "analysis_enabled": setting_flag("PIPELINE_ANALYSIS_ENABLED", settings=settings),
        "requirements_enabled": setting_flag("PIPELINE_REQUIREMENTS_ENABLED", settings=settings),
        "folder_classification_enabled": settings.get(
            "PIPELINE_FOLDER_CLASSIFICATION_ENABLED", "true"
        )
        .strip()
        .lower()
        in {"1", "true", "yes", "on"},
        "topic_classification_enabled": setting_flag(
            "PIPELINE_TOPIC_CLASSIFICATION_ENABLED", settings=settings
        ),
        "parallel_jobs": parallel_jobs,
        "chunk_chars": build_chunk_chars_snapshot(profile, manager),
        "env": collect_report_settings(settings=settings),
    }


@dataclass
class StepRecord:
    name: str
    status: str
    duration_s: float | None = None
    details: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None


@dataclass
class ErrorRecord:
    step: str
    error_type: str
    message: str
    traceback: str | None = None


@dataclass
class LlmCallRecord:
    operation: str
    step: str
    slot_id: str | None
    model: str
    duration_s: float
    prompt_chars: int
    max_tokens: int
    reasoning_effort: str | None
    finish_reason: str | None = None
    usage: dict[str, int] = field(default_factory=dict)


class _StepContext:
    def __init__(self, record: StepRecord) -> None:
        self._record = record

    def set_details(self, details: dict[str, Any]) -> None:
        self._record.details.update(details)

    def mark_skipped(self, reason: str) -> None:
        self._record.status = "skipped"
        self._record.reason = reason

    def mark_warning(self, message: str | None = None) -> None:
        self._record.status = "warning"
        if message:
            self._record.details.setdefault("warning", message)


class ExecutionReportCollector:
    def __init__(
        self,
        *,
        run_id: str,
        recording_id: str,
        profile: RunProfile | None = None,
        model_manager: ModelRouter | None = None,
        profile_overrides: list[str] | None = None,
        parallel_jobs: int = 1,
        settings: RuntimeSettings = DEFAULT_SETTINGS,
    ) -> None:
        self.settings = settings
        self.run_id = run_id
        self.recording_id = recording_id
        self._profile = profile
        self._model_manager = model_manager
        self._profile_overrides = list(profile_overrides or [])
        self._parallel_jobs = parallel_jobs
        self.started_at = _utc_now()
        self.finished_at: datetime | None = None
        self.status = "ok"
        self.steps: list[StepRecord] = []
        self.errors: list[ErrorRecord] = []
        self.llm_calls: list[LlmCallRecord] = []
        self.asr: dict[str, Any] = {}
        self.artifacts: dict[str, Any] = {}

    @contextmanager
    def step(self, name: str) -> Iterator[_StepContext]:
        record = StepRecord(name=name, status="running")
        started = time.perf_counter()
        context = _StepContext(record)
        try:
            yield context
            if record.status == "running":
                record.status = "ok"
        except Exception as exc:
            if isinstance(exc, TranscriptRejectedError):
                record.status = "rejected"
                self.status = "rejected"
            else:
                record.status = "failed"
                self.status = "failed"
            self.record_error(name, exc)
            raise
        finally:
            record.duration_s = _round_seconds(time.perf_counter() - started)
            self.steps.append(record)
            if record.status == "warning" and self.status == "ok":
                self.status = "partial"

    def skip_step(self, name: str, reason: str) -> None:
        self.steps.append(StepRecord(name=name, status="skipped", reason=reason))

    def record_error(self, step: str, exc: Exception, *, include_traceback: bool = True) -> None:
        tb = None
        if include_traceback and exc.__traceback__ is not None:
            tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip()
        secrets = (
            [model.api_key for model in self._profile.models.values()] if self._profile else []
        )
        self.errors.append(
            ErrorRecord(
                step=step,
                error_type=type(exc).__name__,
                message=redact_values(str(exc), secrets),
                traceback=redact_values(tb, secrets) if tb else None,
            )
        )

    def record_llm_call(
        self,
        *,
        operation: str,
        model: str,
        duration_s: float,
        prompt_chars: int,
        max_tokens: int,
        reasoning_effort: str | None,
        slot_id: str | None = None,
        finish_reason: str | None = None,
        usage: dict[str, Any] | None = None,
    ) -> None:
        normalized_usage: dict[str, int] = {}
        if usage:
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = usage.get(key)
                if isinstance(value, int):
                    normalized_usage[key] = value
        self.llm_calls.append(
            LlmCallRecord(
                operation=operation,
                step=operation_to_step(operation),
                slot_id=slot_id,
                model=model,
                duration_s=_round_seconds(duration_s),
                prompt_chars=prompt_chars,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                finish_reason=finish_reason,
                usage=normalized_usage,
            )
        )

    def set_asr(self, details: dict[str, Any]) -> None:
        self.asr.update(details)

    def set_artifacts(self, artifacts: dict[str, Any]) -> None:
        self.artifacts.update(artifacts)

    def llm_call_count_for_step(self, step_name: str) -> int:
        return sum(1 for call in self.llm_calls if call.step == step_name)

    def finalize(self) -> None:
        self.finished_at = _utc_now()

    @property
    def total_duration_s(self) -> float:
        end = self.finished_at or _utc_now()
        return _round_seconds((end - self.started_at).total_seconds())

    def to_dict(self) -> dict[str, Any]:
        profile = self._profile
        return {
            "version": REPORT_VERSION,
            "run_id": self.run_id,
            "recording_id": self.recording_id,
            "status": self.status,
            "started_at": _isoformat(self.started_at),
            "finished_at": _isoformat(self.finished_at) if self.finished_at else None,
            "total_duration_s": self.total_duration_s,
            "profile": build_profile_snapshot(
                profile,
                self._model_manager,
                profile_overrides=self._profile_overrides,
                settings=self.settings,
            )
            if profile is not None
            else None,
            "config": build_config_snapshot(
                profile,
                self._model_manager,
                parallel_jobs=self._parallel_jobs,
                settings=self.settings,
            )
            if profile is not None
            else None,
            "asr": self.asr,
            "steps": [
                {
                    "name": step.name,
                    "status": step.status,
                    **({"duration_s": step.duration_s} if step.duration_s is not None else {}),
                    **({"details": step.details} if step.details else {}),
                    **({"reason": step.reason} if step.reason else {}),
                }
                for step in self.steps
            ],
            "llm_calls": [
                {
                    "operation": call.operation,
                    "step": call.step,
                    "slot_id": call.slot_id,
                    "model": call.model,
                    "duration_s": call.duration_s,
                    "prompt_chars": call.prompt_chars,
                    "max_tokens": call.max_tokens,
                    "reasoning_effort": call.reasoning_effort,
                    **({"finish_reason": call.finish_reason} if call.finish_reason else {}),
                    **({"usage": call.usage} if call.usage else {}),
                }
                for call in self.llm_calls
            ],
            "errors": [
                {
                    "step": error.step,
                    "error_type": error.error_type,
                    "message": error.message,
                    **({"traceback": error.traceback} if error.traceback else {}),
                }
                for error in self.errors
            ],
            "artifacts": self.artifacts,
        }

    def write(self, path: Path) -> None:
        self.finalize()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

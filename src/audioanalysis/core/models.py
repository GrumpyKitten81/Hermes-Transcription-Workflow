"""Models."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Mapping

from audioanalysis.core.chunking import (
    configured_or_derived_chunk_chars,
    derive_analysis_chunk_chars,
    derive_correction_chunk_chars,
    derive_max_tokens,
    derive_requirements_chunk_chars,
)
from audioanalysis.core.diagnostics import diagnostic_url
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

PIPELINE_STEP_NAMES = frozenset(
    {
        "classify_context",
        "infer_label",
        "correct_transcript",
        "analyze_transcript",
        "classify_requirement_topics",
        "extract_requirements",
        "classify_transcript_folders",
        "tag_transcript",
        "repair_llm_json",
    }
)

DEFAULT_STEP_SLOT = "default"


@dataclass(frozen=True)
class AsrConfig:
    engine: str = "whisper_cpp"
    model_path: str | None = None
    beam_size: int | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> AsrConfig:
        if not data:
            return cls()
        engine = str(data.get("engine", "whisper_cpp")).strip() or "whisper_cpp"
        model = data.get("model") or data.get("model_path")
        model_path = str(model).strip() if model else None
        if model_path == "":
            model_path = None
        beam_size = _parse_beam_size(data.get("beam_size"))
        return cls(engine=engine, model_path=model_path, beam_size=beam_size)

    @classmethod
    def from_settings(cls, settings) -> AsrConfig:
        engine = settings.get("LOCAL_ASR_ENGINE", "whisper_cpp").strip() or "whisper_cpp"
        model_path = settings.get("WHISPER_MODEL_PATH", "").strip() or None
        beam_env = settings.get("WHISPER_BEAM_SIZE", "").strip()
        beam_size = max(1, int(beam_env)) if beam_env else None
        return cls(engine=engine, model_path=model_path, beam_size=beam_size)

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "model": self.model_path,
            "beam_size": self.beam_size,
        }


@dataclass(frozen=True)
class ChunkOverrides:
    correction_output_fraction: float | None = None
    requirements_output_fraction: float | None = None
    analysis_output_fraction: float | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ChunkOverrides:
        if not data:
            return cls()
        return cls(
            correction_output_fraction=_optional_float(data.get("correction_output_fraction")),
            requirements_output_fraction=_optional_float(data.get("requirements_output_fraction")),
            analysis_output_fraction=_optional_float(data.get("analysis_output_fraction")),
        )


@dataclass(frozen=True)
class LlmModelConfig:
    slot_id: str
    model: str
    base_url: str
    min_context_length: int
    max_tokens: int | None
    reasoning_effort: str | None
    timeout_seconds: float
    api_key: str = field(default="", repr=False)
    device: str = "local"
    provider: str = "lm_studio"
    effective_context_length: int | None = None
    chunk_overrides: ChunkOverrides = field(default_factory=ChunkOverrides)
    request_lock: Any = field(default=None, compare=False, repr=False)

    @property
    def resolved_context_length(self) -> int:
        if self.effective_context_length is not None:
            return max(self.effective_context_length, self.min_context_length)
        return self.min_context_length

    def with_effective_context(self, context_length: int) -> LlmModelConfig:
        return replace(self, effective_context_length=context_length)

    @property
    def resolved_max_tokens(self) -> int:
        if self.max_tokens is not None:
            return self.max_tokens
        return derive_max_tokens(self.resolved_context_length, settings=self.settings)

    def correction_chunk_chars(self) -> int:
        output_fraction = self.chunk_overrides.correction_output_fraction
        if output_fraction is not None:

            def derive(ctx, max_tok, *, settings=self.settings):
                return derive_correction_chunk_chars(
                    ctx, max_tok, output_fraction=output_fraction, settings=self.settings
                )
        else:
            derive = derive_correction_chunk_chars
        return configured_or_derived_chunk_chars(
            "TRANSCRIPT_CORRECTION_CHUNK_CHARS",
            derive=derive,
            context_length=self.resolved_context_length,
            max_tokens=self.resolved_max_tokens,
            settings=self.settings,
        )

    def analysis_chunk_chars(self) -> int:
        output_fraction = self.chunk_overrides.analysis_output_fraction
        if output_fraction is not None:

            def derive(ctx, max_tok, *, settings=self.settings):
                return derive_analysis_chunk_chars(
                    ctx, max_tok, output_fraction=output_fraction, settings=self.settings
                )
        else:
            derive = derive_analysis_chunk_chars
        return configured_or_derived_chunk_chars(
            "ANALYSIS_CHUNK_CHARS",
            derive=derive,
            context_length=self.resolved_context_length,
            max_tokens=self.resolved_max_tokens,
            settings=self.settings,
        )

    def requirements_chunk_chars(self) -> int:
        output_fraction = self.chunk_overrides.requirements_output_fraction
        if output_fraction is not None:

            def derive(ctx, max_tok, *, settings=self.settings):
                return derive_requirements_chunk_chars(
                    ctx, max_tok, output_fraction=output_fraction, settings=self.settings
                )
        else:
            derive = derive_requirements_chunk_chars
        return configured_or_derived_chunk_chars(
            "REQUIREMENTS_CHUNK_CHARS",
            derive=derive,
            context_length=self.resolved_context_length,
            max_tokens=self.resolved_max_tokens,
            settings=self.settings,
        )

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "model": self.model,
            "base_url": diagnostic_url(self.base_url),
            "device": self.device,
            "min_context_length": self.min_context_length,
            "effective_context_length": self.resolved_context_length,
            "max_tokens": self.max_tokens if self.max_tokens is not None else "auto",
            "resolved_max_tokens": self.resolved_max_tokens,
            "reasoning_effort": self.reasoning_effort or "none",
            "timeout_seconds": self.timeout_seconds,
        }

    settings: RuntimeSettings = field(default=DEFAULT_SETTINGS, repr=False, compare=False)


@dataclass(frozen=True)
class RunProfile:
    version: int
    provider: str
    models: Mapping[str, LlmModelConfig]
    steps: Mapping[str, str]
    asr: AsrConfig = field(default_factory=AsrConfig)

    def __post_init__(self) -> None:
        object.__setattr__(self, "models", MappingProxyType(dict(self.models)))
        object.__setattr__(self, "steps", MappingProxyType(dict(self.steps)))

    @property
    def asr_engine(self) -> str:
        return self.asr.engine

    def resolve_step(self, step: str) -> str:
        if step in self.steps:
            return self.steps[step]
        if DEFAULT_STEP_SLOT in self.models:
            return DEFAULT_STEP_SLOT
        if self.models:
            return next(iter(self.models))
        raise KeyError(f"No model slot configured for step '{step}'.")

    def model_for_step(self, step: str) -> LlmModelConfig:
        slot_id = self.resolve_step(step)
        if slot_id not in self.models:
            raise KeyError(f"Unknown model slot '{slot_id}' for step '{step}'.")
        return self.models[slot_id]


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _parse_beam_size(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return max(1, int(value))

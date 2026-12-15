"""Explicit capabilities shared by processing and application services."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, NoReturn, Optional, Protocol

from audioanalysis.core.models import LlmModelConfig, RunProfile
from audioanalysis.core.prompting import PromptTemplate
from audioanalysis.core.settings import RuntimeSettings
from audioanalysis.core.telemetry import DiagnosticSink
from audioanalysis.core.transcript import ContextClassification


class ModelRouter(Protocol):
    @property
    def profile(self) -> RunProfile: ...
    @property
    def models_used(self) -> dict[str, dict[str, Any]]: ...

    def model_for_step(self, step: str) -> LlmModelConfig: ...
    def preflight_steps(
        self, step_names: tuple[str, ...] | list[str]
    ) -> dict[str, LlmModelConfig]: ...
    def ready_slots(self) -> dict[str, LlmModelConfig]: ...


class ArtifactLayout(Protocol):
    """Paths and publication operations supplied by the recording artifact store."""

    @property
    def run_dir(self) -> Path: ...
    @property
    def recording_id(self) -> str: ...
    @property
    def run_id(self) -> str: ...
    @property
    def language(self) -> str: ...
    @property
    def output_root(self) -> Path | None: ...
    @property
    def purpose_label(self) -> str: ...

    @property
    def cache_dir(self) -> Path: ...
    @property
    def audio_chunks_dir(self) -> Path: ...
    @property
    def chunk_transcripts_dir(self) -> Path: ...
    @property
    def transcript_path(self) -> Path: ...
    @property
    def transcript_json_path(self) -> Path: ...
    @property
    def cleaned_transcript_path(self) -> Path: ...
    @property
    def correction_diff_path(self) -> Path: ...
    @property
    def correction_review_json_path(self) -> Path: ...
    @property
    def correction_review_md_path(self) -> Path: ...
    @property
    def analysis_path(self) -> Path: ...
    @property
    def requirements_path(self) -> Path: ...
    @property
    def folder_classification_path(self) -> Path: ...
    @property
    def topic_classification_path(self) -> Path: ...
    @property
    def meta_path(self) -> Path: ...
    @property
    def execution_report_path(self) -> Path: ...
    def finalize_recording_folder(self, purpose_slug: str) -> ArtifactLayout: ...
    def find_transcript_id_files(self) -> list[Path]: ...
    def write_meta(self, data: dict[str, Any]) -> None: ...


class LayoutFactory(Protocol):
    def for_audio(
        self,
        output_root: Path,
        audio_path: Path,
        *,
        language: str = "",
        run_id: str | None = None,
        input_root: Path | None = None,
    ) -> ArtifactLayout: ...
    def for_run_dir(
        self,
        run_dir: Path,
        *,
        language: str = "",
        recording_id: str | None = None,
        run_id: str | None = None,
    ) -> ArtifactLayout: ...
    def from_run_dir(self, run_dir: Path) -> ArtifactLayout: ...


class Transcriber(Protocol):
    def __call__(
        self,
        audio_path: Path,
        language: str,
        output_dir: Path,
        start_time: Optional[float],
        end_time: Optional[float],
        api_key: str,
        *,
        layout: ArtifactLayout | None = ...,
        backend: str | None = ...,
        model_name: str | None = ...,
        allow_auto_language_for_cloud: bool = ...,
        fail_fast: bool = ...,
        local_asr_engine: str | None = ...,
        settings: RuntimeSettings = ...,
    ) -> List[dict]: ...


class TextCompletion(Protocol):
    def __call__(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        model: LlmModelConfig | None = ...,
        operation: str = ...,
        extra: dict[str, str | int | float] | None = ...,
        reasoning_effort: str | None | object = ...,
        max_tokens: int | None = ...,
        fail_on_length_truncation: bool = ...,
        settings: RuntimeSettings = ...,
        diagnostics: DiagnosticSink | None = ...,
    ) -> str: ...


class JsonCompletion(Protocol):
    def __call__(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        model: LlmModelConfig | None = ...,
        operation: str = ...,
        extra: dict[str, str | int | float] | None = ...,
        max_tokens: int | None = ...,
        settings: RuntimeSettings = ...,
        diagnostics: DiagnosticSink | None = ...,
    ) -> str: ...


class ModelRouterFactory(Protocol):
    def __call__(self, profile: RunProfile, *, settings: RuntimeSettings = ...) -> ModelRouter: ...


class PreprocessedTranscriptWriter(Protocol):
    def __call__(
        self,
        *,
        transcript_path: Path,
        json_path: Path,
        original_text: str,
        cleaned_text: str,
        classification: ContextClassification,
        settings: RuntimeSettings = ...,
    ) -> Path: ...


class TopicReportWriter(Protocol):
    def __call__(
        self,
        topic_classification: dict[str, Any],
        *,
        layout: ArtifactLayout,
        transcript_context_id: str,
        source_file: str | None = ...,
        model_name: str | None = ...,
        settings: RuntimeSettings = ...,
    ) -> Path: ...


def _missing(*args, **kwargs) -> NoReturn:
    raise RuntimeError("An application service was called without its required adapter")


class _UnavailableLayout:
    def for_audio(
        self,
        output_root: Path,
        audio_path: Path,
        *,
        language: str = "",
        run_id: str | None = None,
        input_root: Path | None = None,
    ) -> ArtifactLayout:
        return _missing()

    def for_run_dir(
        self,
        run_dir: Path,
        *,
        language: str = "",
        recording_id: str | None = None,
        run_id: str | None = None,
    ) -> ArtifactLayout:
        return _missing()

    def from_run_dir(self, run_dir: Path) -> ArtifactLayout:
        return _missing()


_UNAVAILABLE_LAYOUT = _UnavailableLayout()


@dataclass(frozen=True)
class AudioServices:
    configure_ffmpeg: Callable[..., Any] = _missing
    resolve_whisper_cli: Callable[..., Any] = _missing
    resolve_whisper_model: Callable[..., Any] = _missing
    save_transcription: Callable[..., Any] = _missing
    transcribe_audio: Transcriber = _missing


@dataclass(frozen=True)
class ProcessServices:
    process_tree: Callable[..., Any] = _missing
    identity: Callable[..., Any] = _missing


@dataclass(frozen=True)
class PromptServices:
    load_analysis_template: Callable[..., PromptTemplate] = _missing
    load_requirements_template: Callable[..., PromptTemplate] = _missing
    load_folder_template: Callable[..., PromptTemplate] = _missing
    enabled_report_prompts: Callable[..., Any] = _missing
    load_context_config: Callable[..., Any] = _missing
    load_report_prompts: Callable[..., Any] = _missing
    load_tagging_config: Callable[..., Any] = _missing
    load_folder_taxonomy_config: Callable[..., Any] = _missing
    load_requirements_config: Callable[..., Any] = _missing


@dataclass(frozen=True)
class StorageServices:
    save_folder_classification: Callable[..., Any] = _missing
    ensure_directory: Callable[[Any], None] = _missing
    write_text: Callable[[Any, str], None] = _missing
    read_json: Callable[..., Any] = _missing
    apply_tags_to_meta: Callable[..., Any] = _missing
    create_transcript_id: Callable[..., Any] = _missing
    parse_recording_timestamp: Callable[..., Any] = _missing
    save_context_classification: Callable[..., Any] = _missing
    save_preprocessed_transcript: PreprocessedTranscriptWriter = _missing
    save_report: Callable[..., Any] = _missing
    save_requirements_report: Callable[..., Any] = _missing
    save_tags: Callable[..., Any] = _missing
    save_topic_classification_report: TopicReportWriter = _missing
    write_correction_review: Callable[..., Any] = _missing
    audio_extensions: frozenset[str] = frozenset()
    file_lock: Callable[..., Any] = _missing
    layout: LayoutFactory = _UNAVAILABLE_LAYOUT
    build_delivery_zip: Callable[..., Any] = _missing
    build_index: Callable[..., Any] = _missing
    build_recording_zip: Callable[..., Any] = _missing
    cleaned_transcript_path_for: Callable[..., Any] = _missing
    discover_inputs: Callable[..., Any] = _missing
    write_json: Callable[..., Any] = _missing


@dataclass(frozen=True)
class TextServices:
    create_router: ModelRouterFactory = _missing
    complete_text: TextCompletion = _missing
    complete_json: JsonCompletion = _missing
    create_response: Callable[..., Any] = _missing


@dataclass(frozen=True)
class Services:
    audio: AudioServices = field(default_factory=AudioServices)
    processes: ProcessServices = field(default_factory=ProcessServices)
    prompts: PromptServices = field(default_factory=PromptServices)
    storage: StorageServices = field(default_factory=StorageServices)
    text: TextServices = field(default_factory=TextServices)
    diagnostics: DiagnosticSink | None = field(default=None, compare=False, repr=False)


DEFAULT_SERVICES = Services()

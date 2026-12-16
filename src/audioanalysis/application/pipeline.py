"""Process a recording and execute registered transcript evaluations."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from audioanalysis.application.correction import correct_transcript_file
from audioanalysis.application.evaluations.catalog import build_evaluation_registry
from audioanalysis.application.evaluations.runner import run_evaluations
from audioanalysis.application.reporting import ExecutionReportCollector
from audioanalysis.config.profiles import resolve_run_profile_path
from audioanalysis.core.audio import resolve_local_asr_engine
from audioanalysis.core.detected_language import (
    LanguageDetectionError,
    normalize_detected_language,
    resolve_fallback_language,
)
from audioanalysis.core.evaluations import EvaluationContext, EvaluationRegistry
from audioanalysis.core.llm_options import local_model_name
from audioanalysis.core.models import RunProfile
from audioanalysis.core.ports import DEFAULT_SERVICES, ModelRouter, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.processing.correction_quality import correction_chunk_chars
from audioanalysis.processing.labeling import DEFAULT_PURPOSE_LABEL, resolve_recording_label


def detected_language(
    transcriptions: list[dict], requested: str, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> str:
    """Resolve the transcript language label for artifacts and LLM steps."""
    if requested != "AUTO":
        return requested

    from collections import Counter

    weights: Counter[str] = Counter()
    for entry in transcriptions:
        normalized = normalize_detected_language(entry.get("language"))
        if not normalized:
            continue
        text = str(entry.get("text", "")).strip()
        weights[normalized] += max(len(text), 1)

    if weights:
        return weights.most_common(1)[0][0]

    try:
        return resolve_fallback_language(settings=settings)
    except LanguageDetectionError:
        return requested


def _asr_details_from_transcript(transcription_details: dict) -> dict:
    chunks = transcription_details.get("chunks")
    total_chunks = transcription_details.get("total_chunks")
    if total_chunks is None and isinstance(chunks, list):
        total_chunks = len(chunks)
    return {
        "engine": transcription_details.get("local_asr_engine"),
        "model": transcription_details.get("asr_model")
        or transcription_details.get("whisper_model"),
        "chunks": total_chunks,
        "audio_duration_s": transcription_details.get("audio_duration_seconds"),
    }


def _recording_time_source(audio_path: Path, *, services: Services = DEFAULT_SERVICES) -> str:
    try:
        return (
            "filename"
            if services.storage.parse_recording_timestamp(audio_path).time_from_name
            else "mtime"
        )
    except OSError:
        return "unknown"


def process_file(
    audio_path: Path,
    language: str,
    output_dir: Path,
    conversation_context: str | None,
    *,
    model_manager: ModelRouter | None = None,
    profile: RunProfile | None = None,
    profile_overrides: list[str] | None = None,
    parallel_jobs: int = 1,
    input_root: Path | None = None,
    evaluation_registry: EvaluationRegistry | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> dict:
    registry = evaluation_registry or build_evaluation_registry(settings=settings)
    layout = services.storage.layout.for_audio(output_dir, audio_path, input_root=input_root)
    resolved_profile = profile or (model_manager.profile if model_manager is not None else None)
    collector = ExecutionReportCollector(
        run_id=layout.run_id,
        recording_id=layout.recording_id,
        profile=resolved_profile,
        model_manager=model_manager,
        profile_overrides=profile_overrides,
        parallel_jobs=parallel_jobs,
        settings=settings,
    )
    saved: dict = {}
    transcript_id = ""
    _tid_path: Path | None = None
    transcription_details: dict = {}
    correction = None
    cleaned_path: Path | None = None
    report_path = None
    requirements_path = None
    topic_classification_path = None
    effective_language = language

    services = replace(services, diagnostics=collector)
    try:
        primary_engine = resolve_local_asr_engine(settings=settings)
        with collector.step("transcribe") as transcribe_step:
            transcriptions = services.audio.transcribe_audio(
                audio_path=audio_path,
                language=language,
                output_dir=layout.cache_dir,
                start_time=None,
                end_time=None,
                api_key="",
                layout=layout,
                backend="local",
                fail_fast=True,
                local_asr_engine=primary_engine,
                settings=settings,
            )
            effective_language = detected_language(transcriptions, language, settings=settings)
            saved = services.audio.save_transcription(
                transcriptions,
                audio_path,
                effective_language,
                output_dir,
                layout=layout,
                backend="local",
                local_asr_engine=primary_engine,
                artifact="default",
                settings=settings,
            )
            transcription_details = json.loads(saved["json_path"].read_text(encoding="utf-8"))
            transcribe_step.set_details(_asr_details_from_transcript(transcription_details))
            collector.set_asr(_asr_details_from_transcript(transcription_details))

        transcript_id, _tid_path = services.storage.create_transcript_id(
            audio_path,
            saved["timestamp"],
            run_dir=layout.run_dir,
        )

        transcript_text = saved["text_path"].read_text(encoding="utf-8")
        with collector.step("infer_label") as label_step:
            try:
                purpose_label = resolve_recording_label(
                    transcript_text,
                    audio_path,
                    model_manager=model_manager,
                    settings=settings,
                    services=services,
                )
            except Exception:  # noqa: BLE001
                purpose_label = DEFAULT_PURPOSE_LABEL
            label_step.set_details(
                {
                    "purpose_label": purpose_label,
                    "llm_calls": collector.llm_call_count_for_step("infer_label"),
                }
            )

        layout = layout.finalize_recording_folder(purpose_label)
        if _tid_path is not None:
            _tid_path = layout.run_dir / _tid_path.name
        saved = {
            "text_path": layout.transcript_path,
            "json_path": layout.transcript_json_path,
        }
        transcription_details = json.loads(saved["json_path"].read_text(encoding="utf-8"))
        collector.set_asr(_asr_details_from_transcript(transcription_details))
        print(f"Output folder: {layout.run_dir}")

        correction_model = (
            model_manager.model_for_step("correct_transcript")
            if model_manager is not None
            else None
        )
        print("\nCorrecting transcript with local LLM...")
        with collector.step("correct_transcript") as correction_step:
            correction = correct_transcript_file(
                saved["text_path"],
                language=effective_language,
                conversation_context=conversation_context,
                cleaned_path=layout.cleaned_transcript_path,
                model_manager=model_manager,
                settings=settings,
                services=services,
            )
            cleaned_path = correction.cleaned_path
            correction_step.set_details(
                {
                    "chunk_chars": correction_chunk_chars(correction_model, settings=settings),
                    "context_id": correction.classification.context_id,
                    "context_label": correction.classification.label,
                    "llm_calls": collector.llm_call_count_for_step("correct_transcript"),
                }
            )
        print(f"Corrected transcript: {cleaned_path}")

        cleaned_text = cleaned_path.read_text(encoding="utf-8")
        evaluations = run_evaluations(
            registry,
            EvaluationContext(
                transcript=cleaned_text,
                language=effective_language,
                context_id=correction.classification.context_id,
                context_label=correction.classification.label,
                is_failure=correction.classification.is_failure,
                layout=layout,
                model_manager=model_manager,
                settings=settings,
                services=services,
            ),
            collector,
        )
        report_path = evaluations.artifacts.get("analysis")
        requirements_path = evaluations.artifacts.get("requirements")
        topic_classification_path = evaluations.artifacts.get("topic_classification")
        tags_path = evaluations.artifacts.get("tags")
        tags_title = (
            evaluations.results["tagging"].value["tags"].get("title", "")
            if "tagging" in evaluations.results
            else ""
        )

        artifacts = {
            "transcript": str(saved["text_path"]),
            "transcript_json": str(saved["json_path"]),
            "transcript_id": str(_tid_path) if _tid_path is not None else None,
            "cleaned_transcript": str(cleaned_path),
            "analysis": str(report_path) if report_path else None,
            "requirements": str(requirements_path) if requirements_path else None,
            "topic_classification": (
                str(topic_classification_path) if topic_classification_path else None
            ),
            "tags": str(tags_path) if tags_path else None,
            "execution_report": str(layout.execution_report_path),
            **evaluations.artifacts,
        }
        collector.set_artifacts(artifacts)

        analysis_model = (
            resolved_profile.models[resolved_profile.resolve_step("analyze_transcript")]
            if resolved_profile is not None
            else None
        )

        layout.write_meta(
            {
                "original_file": str(audio_path),
                "language": effective_language,
                "transcript_id": transcript_id,
                "transcript_context_id": correction.classification.context_id,
                "context_label": correction.classification.label,
                "display_title": tags_title or None,
                "audio_duration_s": transcription_details.get("audio_duration_seconds"),
                "recording_time_source": _recording_time_source(audio_path, services=services),
                "local_analysis_model": (
                    analysis_model.model if analysis_model else local_model_name(settings=settings)
                ),
                "local_analysis_base_url": (
                    analysis_model.to_meta_dict()["base_url"]
                    if analysis_model
                    else settings.get("LOCAL_MODEL_BASE_URL", "http://127.0.0.1:1234/v1").rstrip(
                        "/"
                    )
                ),
                "models_used": model_manager.models_used if model_manager else {},
                "run_profile_path": str(resolve_run_profile_path(settings=settings) or ""),
                "artifacts": artifacts,
            }
        )

        return {
            "run_dir": layout.run_dir,
            "transcript": saved["text_path"],
            "cleaned": cleaned_path,
            "report": Path(report_path) if report_path else None,
            "requirements": Path(requirements_path) if requirements_path else None,
            "transcript_context_id": correction.classification.context_id,
            "language": effective_language,
        }
    except Exception as exc:
        # Keep the original error type, but let the orchestrator locate partial results.
        exc.run_dir = layout.run_dir
        available = {**collector.artifacts, "execution_report": str(layout.execution_report_path)}
        for key, path in {
            "transcript": layout.transcript_path,
            "transcript_json": layout.transcript_json_path,
            "cleaned_transcript": layout.cleaned_transcript_path,
            "tags": layout.run_dir / "tags.json",
        }.items():
            if path.is_file():
                available[key] = str(path)
        collector.set_artifacts(available)
        if layout.transcript_path.is_file():
            layout.write_meta(
                {
                    "original_file": str(audio_path),
                    "language": effective_language,
                    "transcript_id": transcript_id,
                    "pipeline_status": collector.status,
                    "audio_duration_s": transcription_details.get("audio_duration_seconds"),
                    "recording_time_source": _recording_time_source(audio_path, services=services),
                    "transcript_context_id": (
                        correction.classification.context_id if correction else None
                    ),
                    "context_label": (correction.classification.label if correction else None),
                    "models_used": (model_manager.models_used if model_manager else {}),
                    "artifacts": available,
                }
            )
        raise
    finally:
        collector.write(layout.execution_report_path)

"""Existing evaluations expressed as independently registered modules."""

from collections.abc import Mapping

from audioanalysis.core.evaluations import Evaluation, EvaluationContext, EvaluationResult
from audioanalysis.core.settings_flags import setting_flag
from audioanalysis.processing.analysis import analyze_transcript
from audioanalysis.processing.folders import (
    classify_folders_from_transcript,
    pipeline_folder_classification_enabled,
)
from audioanalysis.processing.requirements import (
    classify_requirement_topics,
    extract_requirements_from_transcript,
    should_extract_requirements,
)
from audioanalysis.processing.tagging import (
    pipeline_tagging_enabled,
    tag_transcript_document,
)


def folders(
    ctx: EvaluationContext, dependencies: Mapping[str, EvaluationResult]
) -> EvaluationResult:
    data = classify_folders_from_transcript(
        ctx.transcript,
        transcript_context_id=ctx.context_id,
        source_file=str(ctx.layout.cleaned_transcript_path),
        model_manager=ctx.model_manager,
        settings=ctx.settings,
        services=ctx.services,
    )
    path = ctx.services.storage.save_folder_classification(data, layout=ctx.layout)
    primary = data.get("primary") or {}
    return EvaluationResult(
        data,
        {"folder_classification": path},
        {
            "primary_folder": primary.get("folder"),
            "primary_confidence": primary.get("confidence"),
            "candidate_count": len(data.get("candidates", [])),
        },
    )


def tagging(
    ctx: EvaluationContext, dependencies: Mapping[str, EvaluationResult]
) -> EvaluationResult:
    folder = (
        dependencies["folders"].value
        if "folders" in dependencies
        else ctx.existing.get("folders", {})
    )
    data = tag_transcript_document(
        ctx.transcript,
        transcript_context_id=ctx.context_id,
        context_label=ctx.context_label,
        folder=str((folder.get("primary") or {}).get("folder", "")),
        source_file=str(ctx.layout.cleaned_transcript_path),
        model_manager=ctx.model_manager,
        settings=ctx.settings,
        services=ctx.services,
    )
    path = ctx.services.storage.save_tags(data, ctx.layout.run_dir)
    ctx.services.storage.apply_tags_to_meta(ctx.layout.run_dir, data)
    return EvaluationResult(
        data,
        {"tags": path},
        {
            "title": data["tags"].get("title", ""),
            "keyword_count": len(data["tags"].get("keywords", [])),
        },
    )


def analysis(
    ctx: EvaluationContext, dependencies: Mapping[str, EvaluationResult]
) -> EvaluationResult:
    data = analyze_transcript(
        ctx.transcript,
        transcript_context_id=ctx.context_id,
        model_manager=ctx.model_manager,
        settings=ctx.settings,
        services=ctx.services,
    )
    path = ctx.services.storage.save_report(data, layout=ctx.layout)
    return EvaluationResult(data, {"analysis": path})


def topics(
    ctx: EvaluationContext, dependencies: Mapping[str, EvaluationResult]
) -> EvaluationResult:
    data = classify_requirement_topics(
        ctx.transcript,
        model_manager=ctx.model_manager,
        settings=ctx.settings,
        services=ctx.services,
    )
    model = (
        ctx.model_manager.profile.model_for_step("classify_requirement_topics")
        if ctx.model_manager
        else None
    )
    path = ctx.services.storage.save_topic_classification_report(
        data,
        layout=ctx.layout,
        transcript_context_id=ctx.context_id,
        source_file=str(ctx.layout.cleaned_transcript_path),
        model_name=model.model if model else None,
        settings=ctx.settings,
    )
    return EvaluationResult(
        data,
        {"topic_classification": path},
        {
            "topics_present": data.get("topics_present", []),
        },
    )


def requirements(
    ctx: EvaluationContext, dependencies: Mapping[str, EvaluationResult]
) -> EvaluationResult:
    data = extract_requirements_from_transcript(
        ctx.transcript,
        transcript_context_id=ctx.context_id,
        source_file=str(ctx.layout.cleaned_transcript_path),
        topic_classification=dependencies["topics"].value,
        model_manager=ctx.model_manager,
        settings=ctx.settings,
        services=ctx.services,
    )
    path = ctx.services.storage.save_requirements_report(data, layout=ctx.layout)
    return EvaluationResult(
        data,
        {"requirements": path},
        {
            "requirements_count": len(data["requirements"]),
        },
    )


def _requirements_skip_reason(ctx: EvaluationContext) -> str | None:
    return (
        None
        if should_extract_requirements(
            ctx.context_id,
            settings=ctx.settings,
            services=ctx.services,
        )
        else f"context not eligible: {ctx.context_id}"
    )


def builtin_evaluations() -> tuple[Evaluation, ...]:
    return (
        Evaluation(
            "folders",
            folders,
            "classify_transcript_folders",
            artifact_keys=("folder_classification",),
            enabled=lambda settings: pipeline_folder_classification_enabled(settings=settings),
            skip_reason=lambda ctx: "context not eligible for folder classification"
            if ctx.is_failure or ctx.context_id == "unklar"
            else None,
        ),
        Evaluation(
            "tagging",
            tagging,
            "tag_transcript",
            artifact_keys=("tags",),
            after=("folders",),
            enabled=lambda settings: pipeline_tagging_enabled(settings=settings),
            skip_reason=lambda ctx: "transcript correction failed" if ctx.is_failure else None,
        ),
        Evaluation(
            "analysis",
            analysis,
            "analyze_transcript",
            artifact_keys=("analysis",),
            failure_policy="fail",
            enabled=lambda settings: setting_flag("PIPELINE_ANALYSIS_ENABLED", settings=settings),
        ),
        Evaluation(
            "topics",
            topics,
            "classify_requirement_topics",
            artifact_keys=("topic_classification",),
            enabled=lambda settings: setting_flag(
                "PIPELINE_TOPIC_CLASSIFICATION_ENABLED", settings=settings
            ),
            skip_reason=_requirements_skip_reason,
        ),
        Evaluation(
            "requirements",
            requirements,
            "extract_requirements",
            artifact_keys=("requirements",),
            depends_on=("topics",),
            enabled=lambda settings: setting_flag(
                "PIPELINE_REQUIREMENTS_ENABLED", settings=settings
            ),
            skip_reason=_requirements_skip_reason,
        ),
    )

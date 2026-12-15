"""Reports."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from audioanalysis.core.identifiers import safe_report_id
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

TRANSCRIPT_SOURCE = "transcript"


@dataclass(frozen=True)
class ReportPrompt:
    id: str
    title: str
    prompt: str
    enabled: bool = True
    source: str = TRANSCRIPT_SOURCE
    model: str | dict[str, Any] | None = None
    max_output_tokens: int | None = None


@dataclass(frozen=True)
class GeneratedReport:
    id: str
    title: str
    path: Path
    content: str


@dataclass(frozen=True)
class ResolvedReportModel:
    model: str
    reasoning: dict[str, str] | None = None
    max_output_tokens: int | None = None


def parse_report_model(raw_model: Any) -> str | dict[str, Any] | None:
    if raw_model is None:
        return None
    if isinstance(raw_model, str):
        model = raw_model.strip()
        if not model:
            raise ValueError("Report model must be a non-empty string when provided.")
        return model
    if isinstance(raw_model, dict):
        model_type = str(raw_model.get("type", "")).strip()
        if not model_type:
            raise ValueError("Report model object must define type.")
        return raw_model
    raise ValueError("Report model must be a string or object.")


def parse_report_prompt(item: dict[str, Any]) -> ReportPrompt:
    report_id = safe_report_id(str(item.get("id", "")))
    title = str(item.get("title", "")).strip()
    prompt = str(item.get("prompt", "")).strip()
    if not title or not prompt:
        raise ValueError(f"Report prompt {report_id} must define title and prompt.")

    enabled = item.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"Report prompt {report_id} enabled must be a boolean.")

    source = safe_report_id(str(item.get("source", TRANSCRIPT_SOURCE)))
    model = parse_report_model(item.get("model"))

    max_output_tokens = item.get("max_output_tokens")
    if max_output_tokens is not None and not isinstance(max_output_tokens, int):
        raise ValueError(f"Report prompt {report_id} max_output_tokens must be an integer.")

    return ReportPrompt(
        id=report_id,
        title=title,
        prompt=prompt,
        enabled=enabled,
        source=source,
        model=model,
        max_output_tokens=max_output_tokens,
    )


def validate_report_sources(prompts: list[ReportPrompt]) -> None:
    by_id = {report.id: report for report in prompts}
    for report in prompts:
        if report.source == TRANSCRIPT_SOURCE:
            continue
        if report.source not in by_id:
            raise ValueError(
                f"Report {report.id} references unknown source report: {report.source}"
            )


def topological_sort_reports(prompts: list[ReportPrompt]) -> list[ReportPrompt]:
    validate_report_sources(prompts)
    by_id = {report.id: report for report in prompts}
    visiting: set[str] = set()
    visited: set[str] = set()
    ordered: list[ReportPrompt] = []

    def visit(report_id: str) -> None:
        if report_id in visited:
            return
        if report_id in visiting:
            raise ValueError(f"Cyclic report dependency detected at: {report_id}")

        visiting.add(report_id)
        report = by_id[report_id]
        if report.source != TRANSCRIPT_SOURCE:
            visit(report.source)
        visiting.remove(report_id)
        visited.add(report_id)
        ordered.append(report)

    for report in prompts:
        visit(report.id)

    return ordered


def source_label_for_report(report: ReportPrompt, prompts_by_id: dict[str, ReportPrompt]) -> str:
    if report.source == TRANSCRIPT_SOURCE:
        return "Transcript"
    return prompts_by_id[report.source].title


def markdown_report_filename(base_name: str, report_id: str) -> str:
    return f"{base_name}_{safe_report_id(report_id)}.md"


def count_words(text: str) -> int:
    return len(text.split())


def resolve_by_word_count_model(
    source_text: str, model_config: dict[str, Any], *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> ResolvedReportModel:
    threshold = int(
        settings.get(
            "REPORT_WORD_THRESHOLD",
            str(model_config.get("threshold", 250)),
        )
    )
    short_model = settings.get(
        "OPENAI_SUMMARY_MODEL_SHORT",
        str(model_config.get("short", "gpt-4o-mini")),
    )
    long_model = settings.get(
        "OPENAI_SUMMARY_MODEL_LONG",
        str(model_config.get("long", "gpt-5.5")),
    )
    reasoning_effort = settings.get(
        "OPENAI_SUMMARY_REASONING_EFFORT",
        str(model_config.get("reasoning_effort", "high")),
    )
    max_output_tokens = model_config.get("max_output_tokens")
    env_max_output_tokens = settings.get("OPENAI_SUMMARY_MAX_OUTPUT_TOKENS")
    if env_max_output_tokens:
        max_output_tokens = int(env_max_output_tokens)
    elif max_output_tokens is not None:
        max_output_tokens = int(max_output_tokens)

    if count_words(source_text) <= threshold:
        return ResolvedReportModel(model=short_model, max_output_tokens=max_output_tokens)

    return ResolvedReportModel(
        model=long_model,
        reasoning={"effort": reasoning_effort},
        max_output_tokens=max_output_tokens,
    )


def resolve_report_model(
    report: ReportPrompt, source_text: str, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> ResolvedReportModel:
    if isinstance(report.model, str):
        return ResolvedReportModel(
            model=report.model,
            max_output_tokens=report.max_output_tokens,
        )

    if isinstance(report.model, dict):
        model_type = str(report.model.get("type", "")).strip()
        if model_type == "by_word_count":
            resolved = resolve_by_word_count_model(source_text, report.model, settings=settings)
            if report.max_output_tokens is not None:
                return ResolvedReportModel(
                    model=resolved.model,
                    reasoning=resolved.reasoning,
                    max_output_tokens=report.max_output_tokens,
                )
            return resolved
        raise ValueError(f"Unsupported report model type for {report.id}: {model_type}")

    fallback_model = settings.get(
        "OPENAI_REPORT_MODEL",
        settings.get("OPENAI_TEXT_MODEL", "gpt-4o-mini"),
    )
    return ResolvedReportModel(
        model=fallback_model,
        max_output_tokens=report.max_output_tokens,
    )

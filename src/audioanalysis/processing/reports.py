"""
Prompt-driven transcript reports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from audioanalysis.core.ports import DEFAULT_SERVICES, Services
from audioanalysis.core.reports import (
    TRANSCRIPT_SOURCE,
    GeneratedReport,
    ReportPrompt,
    markdown_report_filename,
    resolve_report_model,
    source_label_for_report,
)
from audioanalysis.core.responses import extract_response_text
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def run_report_prompt(
    report: ReportPrompt,
    source_text: str,
    source_label: str,
    language: str,
    metadata: dict[str, Any],
    api_key: str,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> str:
    resolved = resolve_report_model(report, source_text, settings=settings)
    prompt = (
        f"{report.prompt}\n\n"
        "Context:\n"
        f"- Detected language: {language}\n"
        f"- Source file: {metadata.get('audio_path', '')}\n"
        f"- Recording timestamp: {metadata.get('recording_timestamp', '')}\n\n"
        f"{source_label}:\n"
        f"{source_text}"
    )
    response = services.text.create_response(
        model=resolved.model,
        input=prompt,
        api_key=api_key,
        max_output_tokens=resolved.max_output_tokens,
        reasoning=resolved.reasoning,
        settings=settings,
    )
    return extract_response_text(response)


def run_reports(
    transcript: str,
    language: str,
    metadata: dict[str, Any],
    output_dir: Path,
    api_key: str,
    config_path: Path | None = None,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> list[GeneratedReport]:
    services.storage.ensure_directory(output_dir)
    base_name = str(metadata.get("base_name", "audio_report"))
    all_prompts = services.prompts.load_report_prompts(config_path, settings=settings)
    prompts_by_id = {report.id: report for report in all_prompts}
    generated: list[GeneratedReport] = []
    outputs: dict[str, str] = {}

    for report in services.prompts.enabled_report_prompts(config_path, settings=settings):
        if report.source == TRANSCRIPT_SOURCE:
            source_text = transcript
        else:
            source_text = outputs[report.source]

        source_label = source_label_for_report(report, prompts_by_id)
        content = run_report_prompt(
            report=report,
            source_text=source_text,
            source_label=source_label,
            language=language,
            metadata=metadata,
            api_key=api_key,
            settings=settings,
            services=services,
        )
        outputs[report.id] = content
        path = output_dir / markdown_report_filename(base_name, report.id)
        services.storage.write_text(path, content.strip() + "\n")
        generated.append(
            GeneratedReport(id=report.id, title=report.title, path=path, content=content)
        )

    return generated

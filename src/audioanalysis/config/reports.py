"""Reports."""

from __future__ import annotations

import json
from pathlib import Path

from audioanalysis.config.resources import resource_root
from audioanalysis.core.reports import ReportPrompt, parse_report_prompt, topological_sort_reports
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

DEFAULT_PROMPT_CONFIG = resource_root() / "reports.json"


def load_report_prompts(
    config_path: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> list[ReportPrompt]:
    path = config_path or Path(settings.get("PROMPT_CONFIG_PATH", DEFAULT_PROMPT_CONFIG))
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_reports = data.get("reports")
    if not isinstance(raw_reports, list) or not raw_reports:
        raise ValueError(f"Prompt config must contain a non-empty reports list: {path}")

    prompts: list[ReportPrompt] = []
    seen_ids: set[str] = set()
    for item in raw_reports:
        if not isinstance(item, dict):
            raise ValueError("Each report prompt must be an object.")
        report = parse_report_prompt(item)
        if report.id in seen_ids:
            raise ValueError(f"Duplicate report id in prompt config: {report.id}")
        prompts.append(report)
        seen_ids.add(report.id)

    topological_sort_reports(prompts)
    return prompts


def enabled_report_prompts(
    config_path: Path | None = None, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> list[ReportPrompt]:
    prompts = [
        report for report in load_report_prompts(config_path, settings=settings) if report.enabled
    ]
    if not prompts:
        raise ValueError("At least one enabled report prompt is required.")
    return topological_sort_reports(prompts)

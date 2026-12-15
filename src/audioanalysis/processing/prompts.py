"""Compose model prompts from loaded data without filesystem or provider access."""

from __future__ import annotations

from typing import Any

from audioanalysis.core.prompting import PromptTemplate
from audioanalysis.core.requirements import (
    build_topic_list_for_classification,
    format_topics_present_summary,
)
from audioanalysis.core.taxonomy import build_label_list_for_classification


def resolve_context_prompt(
    context_prompts: dict[str, str], transcript_context_id: str | None
) -> str:
    if not transcript_context_id:
        return ""
    return context_prompts.get(transcript_context_id.strip(), "")


def format_analysis_segment_hint(segment_index: int | None, total_segments: int | None) -> str:
    if segment_index is None or total_segments is None:
        return ""
    if total_segments == 1:
        return ""
    return (
        f"Dies ist Abschnitt {segment_index} von {total_segments} eines längeren Gesprächs. "
        "Analysiere nur den folgenden Transkript-Abschnitt. "
        "Erstelle keinen separaten Management-Summary-Block; "
        "fokussiere auf die Themen in diesem Abschnitt.\n\n"
    )


def build_analysis_prompts(
    transcript: str,
    transcript_context_id: str | None = None,
    *,
    segment_index: int | None = None,
    total_segments: int | None = None,
    template: PromptTemplate,
) -> tuple[str, str]:
    config = template.config
    example = template.example
    system_prompt = config["system_prompt"]
    context_prompt = resolve_context_prompt(
        config.get("context_prompts", {}), transcript_context_id
    )
    if context_prompt:
        system_prompt = f"{system_prompt}\n\n{context_prompt}"
    segment_hint = format_analysis_segment_hint(segment_index, total_segments)
    user_prompt = config["user_prompt_template"].format(
        example=example, transcript=f"{segment_hint}{transcript}"
    )
    return (system_prompt, user_prompt)


def _classification_segment_hint(segment_index: int | None, total_segments: int | None) -> str:
    if segment_index is None or total_segments is None:
        return ""
    return (
        f"Dies ist Abschnitt {segment_index} von {total_segments}. "
        "Berücksichtige nur den folgenden Transkript-Abschnitt.\n\n"
    )


def build_topic_classification_prompts(
    transcript: str,
    *,
    segment_index: int | None = None,
    total_segments: int | None = None,
    template: PromptTemplate,
) -> tuple[str, str]:
    config = template.config
    example = template.example
    topic_list = build_topic_list_for_classification(config["topics"])
    user_prompt = config["classification_prompt"].format(topic_list=topic_list, example=example)
    segment_hint = _classification_segment_hint(segment_index, total_segments)
    user_prompt = f"{user_prompt}\n\n---\n\n{segment_hint}Transkript:\n\n{transcript}"
    return (config["classification_system_prompt"], user_prompt)


def build_requirements_extraction_prompts(
    transcript: str,
    topic_classification: dict[str, Any],
    *,
    segment_index: int | None = None,
    total_segments: int | None = None,
    template: PromptTemplate,
) -> tuple[str, str]:
    config = template.config
    example = template.example
    topics_present = format_topics_present_summary(topic_classification)
    segment_hint = _classification_segment_hint(segment_index, total_segments)
    transcript_block = f"{segment_hint}{transcript}" if segment_hint else transcript
    user_prompt = config["extraction_prompt_template"].format(
        topics_present=topics_present or "(keine)", example=example, transcript=transcript_block
    )
    return (config["extraction_system_prompt"], user_prompt)


def build_folder_classification_prompts(
    transcript: str,
    *,
    segment_index: int | None = None,
    total_segments: int | None = None,
    template: PromptTemplate,
) -> tuple[str, str]:
    config = template.config
    example = template.example
    label_list = build_label_list_for_classification(config)
    user_prompt = config["classification_prompt"].format(label_list=label_list, example=example)
    segment_hint = _classification_segment_hint(segment_index, total_segments)
    user_prompt = f"{user_prompt}\n\n---\n\n{segment_hint}Transkript:\n\n{transcript}"
    return (config["classification_system_prompt"], user_prompt)

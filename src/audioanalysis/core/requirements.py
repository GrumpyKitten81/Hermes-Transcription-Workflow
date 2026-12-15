"""Requirements."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Any

from audioanalysis.core.identifiers import safe_report_id

MAX_MERGED_RATIONALE_CHARS = 500


class RequirementsConfigError(ValueError):
    """Raised when requirements config or LLM JSON payload is invalid."""


@dataclass(frozen=True)
class RequirementTopic:
    id: str
    label: str
    classification_hint: str


def parse_requirement_topic(item: dict[str, Any]) -> RequirementTopic:
    topic_id = safe_report_id(str(item.get("id", "")))
    label = str(item.get("label", "")).strip()
    classification_hint = str(item.get("classification_hint", "")).strip()
    if not label or not classification_hint:
        raise RequirementsConfigError(
            f"Requirement topic {topic_id} must define label and classification_hint."
        )
    return RequirementTopic(
        id=topic_id,
        label=label,
        classification_hint=classification_hint,
    )


def topic_by_id(topics: list[RequirementTopic]) -> dict[str, RequirementTopic]:
    return {topic.id: topic for topic in topics}


def resolve_requirement_topic_id(topic_id: str, known_ids: list[str]) -> str | None:
    """Map LLM topic ids to configured ids, tolerating minor typos."""
    normalized = safe_report_id(str(topic_id))
    if normalized in known_ids:
        return normalized

    for known in known_ids:
        if len(normalized) >= 6 and (known.startswith(normalized) or normalized.startswith(known)):
            return known

    matches = difflib.get_close_matches(normalized, known_ids, n=1, cutoff=0.8)
    return matches[0] if matches else None


def build_topic_list_for_classification(topics: list[RequirementTopic]) -> str:
    lines = []
    for topic in topics:
        lines.append(f"- {topic.id}: {topic.label} — {topic.classification_hint}")
    return "\n".join(lines)


def format_topics_present_summary(topic_classification: dict[str, Any]) -> str:
    topics = topic_classification.get("topics", [])
    if not isinstance(topics, list):
        return ""

    present_lines = []
    for item in topics:
        if not isinstance(item, dict) or not item.get("present"):
            continue
        topic_id = str(item.get("id", "")).strip()
        label = str(item.get("label", "")).strip()
        rationale = str(item.get("rationale", "")).strip()
        present_lines.append(f"- {topic_id}: {label} — {rationale}")

    topics_present = topic_classification.get("topics_present", [])
    if isinstance(topics_present, list) and topics_present and not present_lines:
        present_lines = [f"- {topic_id}" for topic_id in topics_present if str(topic_id).strip()]

    return "\n".join(present_lines)


def merge_topic_classifications(
    classifications: list[dict[str, Any]],
    topics: list[RequirementTopic],
) -> dict[str, Any]:
    if not classifications:
        return validate_topic_classification(
            {"topic_classification": {"topics": [], "topics_present": []}},
            topics,
        )
    if len(classifications) == 1:
        return classifications[0]

    rationales: dict[str, list[str]] = {topic.id: [] for topic in topics}
    present_flags: dict[str, bool] = {topic.id: False for topic in topics}

    for classification in classifications:
        for item in classification.get("topics", []):
            if not isinstance(item, dict):
                continue
            topic_id = str(item.get("id", "")).strip()
            if topic_id not in present_flags:
                continue
            if item.get("present"):
                present_flags[topic_id] = True
                rationale = str(item.get("rationale", "")).strip()
                if rationale and rationale not in rationales[topic_id]:
                    rationales[topic_id].append(rationale)

    merged_topics: list[dict[str, Any]] = []
    for topic in topics:
        merged_rationale = " | ".join(rationales[topic.id])
        if len(merged_rationale) > MAX_MERGED_RATIONALE_CHARS:
            merged_rationale = merged_rationale[: MAX_MERGED_RATIONALE_CHARS - 3] + "..."
        merged_topics.append(
            {
                "id": topic.id,
                "label": topic.label,
                "present": present_flags[topic.id],
                "rationale": merged_rationale,
            }
        )

    return validate_topic_classification(
        {
            "topic_classification": {
                "topics": merged_topics,
                "topics_present": [topic["id"] for topic in merged_topics if topic["present"]],
            }
        },
        topics,
    )


def _normalize_requirement_statement(statement: str) -> str:
    return re.sub(r"\s+", " ", statement.strip().lower())


def merge_requirements(
    requirement_lists: list[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for requirement_list in requirement_lists:
        for requirement in requirement_list:
            statement = str(requirement.get("statement", "")).strip()
            if not statement:
                continue
            key = _normalize_requirement_statement(statement)
            if key in seen:
                continue
            seen.add(key)
            merged.append(requirement)
    return merged


def validate_topic_classification(
    payload: dict[str, Any],
    topics: list[RequirementTopic],
) -> dict[str, Any]:
    by_id = topic_by_id(topics)
    topic_classification = payload.get("topic_classification")
    if not isinstance(topic_classification, dict):
        raise RequirementsConfigError("Payload must contain topic_classification object.")

    raw_topics = topic_classification.get("topics")
    if not isinstance(raw_topics, list):
        raise RequirementsConfigError("topic_classification.topics must be a list.")

    validated_topics: list[dict[str, Any]] = []
    known_ids = [topic.id for topic in topics]
    for item in raw_topics:
        if not isinstance(item, dict):
            continue
        raw_topic_id = safe_report_id(str(item.get("id", "")))
        topic_id = resolve_requirement_topic_id(raw_topic_id, known_ids)
        if topic_id is None:
            raise RequirementsConfigError(f"Unknown requirement topic id: {raw_topic_id}")
        validated_topics.append(
            {
                "id": topic_id,
                "label": str(item.get("label", by_id[topic_id].label)).strip()
                or by_id[topic_id].label,
                "present": bool(item.get("present", False)),
                "rationale": str(item.get("rationale", "")).strip(),
            }
        )

    validated_ids = {topic["id"] for topic in validated_topics}
    for topic in topics:
        if topic.id not in validated_ids:
            validated_topics.append(
                {
                    "id": topic.id,
                    "label": topic.label,
                    "present": False,
                    "rationale": "",
                }
            )

    topics_present = [topic["id"] for topic in validated_topics if topic.get("present") is True]
    return {
        "topics_present": topics_present,
        "topics": validated_topics,
    }


def validate_requirements_payload(
    payload: dict[str, Any],
    topics: list[RequirementTopic],
) -> dict[str, Any]:
    by_id = topic_by_id(topics)
    topic_classification = validate_topic_classification(payload, topics)

    raw_requirements = payload.get("requirements", [])
    if raw_requirements is None:
        raw_requirements = []
    if not isinstance(raw_requirements, list):
        raise RequirementsConfigError("requirements must be a list.")

    validated_requirements: list[dict[str, Any]] = []
    for index, item in enumerate(raw_requirements, start=1):
        if not isinstance(item, dict):
            continue
        statement = str(item.get("statement", "")).strip()
        if not statement:
            raise RequirementsConfigError(f"Requirement #{index} must define statement.")

        raw_topic_ids = item.get("topic_ids", [])
        if not isinstance(raw_topic_ids, list) or not raw_topic_ids:
            raise RequirementsConfigError(f"Requirement #{index} must define topic_ids.")
        topic_ids = []
        known_ids = list(by_id.keys())
        for raw_id in raw_topic_ids:
            raw_topic_id = safe_report_id(str(raw_id))
            topic_id = resolve_requirement_topic_id(raw_topic_id, known_ids)
            if topic_id is None:
                raise RequirementsConfigError(
                    f"Requirement #{index} references unknown topic id: {raw_topic_id}"
                )
            topic_ids.append(topic_id)

        source = item.get("source", {})
        if not isinstance(source, dict):
            raise RequirementsConfigError(f"Requirement #{index} must define source object.")
        quote = str(source.get("quote", "")).strip()
        context = str(source.get("context", "")).strip()
        if not quote or not context:
            raise RequirementsConfigError(
                f"Requirement #{index} must define source.quote and source.context."
            )

        metadata = item.get("metadata", {})
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise RequirementsConfigError(f"Requirement #{index} metadata must be an object.")

        requirement_id = str(item.get("id", "")).strip() or f"req-{index:03d}"
        validated_requirements.append(
            {
                "id": requirement_id,
                "statement": statement,
                "topic_ids": topic_ids,
                "source": {"quote": quote, "context": context},
                "metadata": {
                    "product_mentions": _string_list(metadata.get("product_mentions")),
                    "process_mentions": _string_list(metadata.get("process_mentions")),
                    "priority_hint": str(metadata.get("priority_hint", "unklar")).strip()
                    or "unklar",
                    "requirement_type": _normalize_requirement_type(
                        metadata.get("requirement_type")
                    ),
                    "speaker_hint": str(metadata.get("speaker_hint", "")).strip(),
                },
            }
        )

    return {
        "topic_classification": topic_classification,
        "requirements": validated_requirements,
    }


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _normalize_requirement_type(value: Any) -> str:
    normalized = str(value or "unklar").strip().lower()
    if normalized in {"functional", "non_functional"}:
        return normalized
    return "unklar"

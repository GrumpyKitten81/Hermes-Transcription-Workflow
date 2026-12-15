"""Taxonomy."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Any

from audioanalysis.core.identifiers import safe_report_id
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


class FolderTaxonomyConfigError(ValueError):
    """Raised when folder taxonomy config or LLM JSON payload is invalid."""


@dataclass(frozen=True)
class FolderLabel:
    id: str
    label: str
    description: str
    folder: str
    category_id: str
    category_label: str


@dataclass(frozen=True)
class FolderCategory:
    id: str
    label: str
    description: str
    labels: tuple[FolderLabel, ...]


def _parse_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, confidence))


def parse_folder_label(item: dict[str, Any], *, category: FolderCategory) -> FolderLabel:
    label_id = safe_report_id(str(item.get("id", "")))
    label = str(item.get("label", "")).strip()
    description = str(item.get("description", "")).strip()
    folder = str(item.get("folder", "")).strip().replace("\\", "/")
    if not label_id or not label or not description or not folder:
        raise FolderTaxonomyConfigError(
            f"Label in category {category.id} must define id, label, description, and folder."
        )
    if ".." in folder.split("/"):
        raise FolderTaxonomyConfigError(f"Invalid folder path for label {label_id}: {folder}")
    return FolderLabel(
        id=label_id,
        label=label,
        description=description,
        folder=folder,
        category_id=category.id,
        category_label=category.label,
    )


def parse_folder_category(item: dict[str, Any]) -> FolderCategory:
    category_id = safe_report_id(str(item.get("id", "")))
    label = str(item.get("label", "")).strip()
    description = str(item.get("description", "")).strip()
    if not category_id or not label:
        raise FolderTaxonomyConfigError("Each category must define id and label.")

    raw_labels = item.get("labels", [])
    if not isinstance(raw_labels, list) or not raw_labels:
        raise FolderTaxonomyConfigError(
            f"Category {category_id} must define a non-empty labels array."
        )

    category = FolderCategory(
        id=category_id,
        label=label,
        description=description,
        labels=(),
    )
    labels = tuple(
        parse_folder_label(raw, category=category) for raw in raw_labels if isinstance(raw, dict)
    )
    if not labels:
        raise FolderTaxonomyConfigError(f"Category {category_id} has no valid labels.")
    return FolderCategory(id=category_id, label=label, description=description, labels=labels)


def parse_unknown_label(item: dict[str, Any]) -> FolderLabel:
    if not isinstance(item, dict):
        raise FolderTaxonomyConfigError("unknown must be an object.")
    label_id = safe_report_id(str(item.get("id", "")))
    label = str(item.get("label", "")).strip()
    description = str(item.get("description", "")).strip()
    folder = str(item.get("folder", "")).strip().replace("\\", "/")
    if not label_id or not label or not folder:
        raise FolderTaxonomyConfigError("unknown must define id, label, and folder.")
    return FolderLabel(
        id=label_id,
        label=label,
        description=description,
        folder=folder,
        category_id="_meta",
        category_label="",
    )


def labels_by_id(labels: tuple[FolderLabel, ...] | list[FolderLabel]) -> dict[str, FolderLabel]:
    return {label.id: label for label in labels}


def resolve_folder_label_id(label_id: str, known_ids: list[str]) -> str | None:
    normalized = safe_report_id(str(label_id))
    if normalized in known_ids:
        return normalized

    for known in known_ids:
        if len(normalized) >= 6 and (known.startswith(normalized) or normalized.startswith(known)):
            return known

    matches = difflib.get_close_matches(normalized, known_ids, n=1, cutoff=0.8)
    return matches[0] if matches else None


def build_label_list_for_classification(config: dict[str, Any]) -> str:
    lines: list[str] = []
    for category in config["categories"]:
        lines.append(f"## {category.id}: {category.label}")
        if category.description:
            lines.append(f"   {category.description}")
        for label in category.labels:
            lines.append(
                f"- {label.id}: {label.label} — {label.description} (Ordner: {label.folder})"
            )
        lines.append("")
    unknown: FolderLabel = config["unknown"]
    lines.append("## Sonderfall")
    lines.append(
        f"- {unknown.id}: {unknown.label} — {unknown.description} (Ordner: {unknown.folder})"
    )
    return "\n".join(lines).strip()


def effective_confidence_thresholds(
    config: dict[str, Any], *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> dict[str, float]:
    primary = config["min_primary_confidence"]
    candidate = config["min_candidate_confidence"]
    primary_env = settings.get("FOLDER_CLASSIFICATION_MIN_CONFIDENCE", "").strip()
    candidate_env = settings.get("FOLDER_CLASSIFICATION_MIN_CANDIDATE_CONFIDENCE", "").strip()
    if primary_env:
        primary = _parse_confidence(primary_env)
    if candidate_env:
        candidate = _parse_confidence(candidate_env)
    return {
        "min_primary_confidence": primary,
        "min_candidate_confidence": candidate,
    }


def validate_folder_classification(
    payload: dict[str, Any], config: dict[str, Any], *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> dict[str, Any]:
    by_id = labels_by_id(config["labels"])
    known_ids = list(by_id.keys())

    folder_classification = payload.get("folder_classification")
    if not isinstance(folder_classification, dict):
        folder_classification = payload

    raw_labels = folder_classification.get("labels")
    if not isinstance(raw_labels, list):
        raise FolderTaxonomyConfigError("folder_classification.labels must be a list.")

    seen: dict[str, dict[str, Any]] = {}
    for item in raw_labels:
        if not isinstance(item, dict):
            continue
        raw_id = safe_report_id(str(item.get("id", "")))
        resolved_id = resolve_folder_label_id(raw_id, known_ids)
        if resolved_id is None:
            raise FolderTaxonomyConfigError(f"Unknown folder label id: {raw_id}")
        confidence = _parse_confidence(item.get("confidence", 0))
        rationale = str(item.get("rationale", "")).strip()
        existing = seen.get(resolved_id)
        if existing is None or confidence > existing["confidence"]:
            seen[resolved_id] = {
                "id": resolved_id,
                "category_id": by_id[resolved_id].category_id,
                "category_label": by_id[resolved_id].category_label,
                "label": by_id[resolved_id].label,
                "folder": by_id[resolved_id].folder,
                "confidence": confidence,
                "rationale": rationale,
            }

    validated_labels: list[dict[str, Any]] = []
    for label_id in known_ids:
        meta = by_id[label_id]
        entry = seen.get(
            label_id,
            {
                "id": label_id,
                "category_id": meta.category_id,
                "category_label": meta.category_label,
                "label": meta.label,
                "folder": meta.folder,
                "confidence": 0.0,
                "rationale": "",
            },
        )
        validated_labels.append(entry)

    thresholds = effective_confidence_thresholds(config, settings=settings)
    sorted_by_confidence = sorted(
        validated_labels,
        key=lambda item: (-item["confidence"], item["id"]),
    )
    candidates = [
        dict(item)
        for item in sorted_by_confidence
        if item["confidence"] >= thresholds["min_candidate_confidence"]
        and item["id"] != config["unknown_label_id"]
    ]

    primary: dict[str, Any] | None = None
    top = sorted_by_confidence[0] if sorted_by_confidence else None
    if (
        top
        and top["id"] != config["unknown_label_id"]
        and top["confidence"] >= thresholds["min_primary_confidence"]
    ):
        primary = {
            "id": top["id"],
            "category_id": top["category_id"],
            "category_label": top["category_label"],
            "label": top["label"],
            "folder": top["folder"],
            "confidence": top["confidence"],
            "assigned": True,
        }

    return {
        "labels": validated_labels,
        "candidates": candidates,
        "primary": primary,
        "thresholds": thresholds,
    }


def merge_folder_classifications(
    classifications: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> dict[str, Any]:
    if not classifications:
        return build_folder_classification_result({}, config, settings=settings)

    if len(classifications) == 1:
        return build_folder_classification_result(classifications[0], config, settings=settings)

    labels_by_id(config["labels"])
    rationales: dict[str, list[str]] = {label.id: [] for label in config["labels"]}
    max_confidence: dict[str, float] = {label.id: 0.0 for label in config["labels"]}

    for classification in classifications:
        for item in classification.get("labels", []):
            if not isinstance(item, dict):
                continue
            label_id = str(item.get("id", "")).strip()
            if label_id not in max_confidence:
                continue
            confidence = _parse_confidence(item.get("confidence", 0))
            if confidence > max_confidence[label_id]:
                max_confidence[label_id] = confidence
            rationale = str(item.get("rationale", "")).strip()
            if rationale and rationale not in rationales[label_id]:
                rationales[label_id].append(rationale)

    merged_labels: list[dict[str, Any]] = []
    for label in config["labels"]:
        merged_rationale = " | ".join(rationales[label.id])
        if len(merged_rationale) > MAX_MERGED_RATIONALE_CHARS:
            merged_rationale = merged_rationale[: MAX_MERGED_RATIONALE_CHARS - 3] + "..."
        merged_labels.append(
            {
                "id": label.id,
                "category_id": label.category_id,
                "category_label": label.category_label,
                "label": label.label,
                "folder": label.folder,
                "confidence": max_confidence[label.id],
                "rationale": merged_rationale,
            }
        )

    return build_folder_classification_result({"labels": merged_labels}, config, settings=settings)


def build_folder_classification_result(
    raw_classification: dict[str, Any],
    config: dict[str, Any],
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> dict[str, Any]:
    validated = validate_folder_classification(
        {"folder_classification": raw_classification}, config, settings=settings
    )
    unknown = config["unknown"]
    thresholds = validated["thresholds"]
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "primary": validated["primary"],
        "candidates": validated["candidates"],
        "labels": validated["labels"],
        "thresholds": thresholds,
        "unknown": {
            "id": unknown.id,
            "label": unknown.label,
            "folder": unknown.folder,
        },
    }


MAX_MERGED_RATIONALE_CHARS = 500
ARTIFACT_SCHEMA_VERSION = 1

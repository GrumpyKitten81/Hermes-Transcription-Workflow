"""Contracts and dependency planning for transcript evaluations."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from audioanalysis.core.ports import ArtifactLayout, ModelRouter, Services
from audioanalysis.core.settings import RuntimeSettings


def validate_evaluation_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9_-]*", value):
        raise ValueError(f"Invalid evaluation id: {value!r}")
    return value


@dataclass(frozen=True)
class EvaluationContext:
    transcript: str
    language: str
    context_id: str
    context_label: str
    is_failure: bool
    layout: ArtifactLayout
    model_manager: ModelRouter | None
    settings: RuntimeSettings
    services: Services
    existing: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationResult:
    value: Any
    artifacts: Mapping[str, Path] = field(default_factory=dict)
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Evaluation:
    id: str
    run: Callable[[EvaluationContext, Mapping[str, EvaluationResult]], EvaluationResult]
    step: str = ""
    artifact_keys: tuple[str, ...] = ()
    model_steps: tuple[str, ...] | None = None
    depends_on: tuple[str, ...] = ()
    after: tuple[str, ...] = ()
    enabled: Callable[[RuntimeSettings], bool] = lambda _: True
    skip_reason: Callable[[EvaluationContext], str | None] = lambda _: None
    failure_policy: Literal["warning", "fail"] = "warning"
    output_format: Literal["json", "markdown"] = "json"
    version: str = "1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "step", self.step or self.id)
        for name in ("artifact_keys", "model_steps", "depends_on", "after"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, tuple(value))

    @property
    def routing_steps(self) -> tuple[str, ...]:
        return (self.step,) if self.model_steps is None else self.model_steps

    @property
    def output_keys(self) -> tuple[str, ...]:
        return self.artifact_keys or (f"evaluation:{self.id}",)


class EvaluationRegistry:
    """Immutable catalog; dependencies are included and ordered before consumers."""

    def __init__(self, evaluations: Sequence[Evaluation]):
        entries: dict[str, Evaluation] = {}
        steps: set[str] = {"transcribe", "infer_label", "correct_transcript"}
        artifact_keys: set[str] = {
            "evaluations",
            "transcript",
            "cleaned_transcript",
            "execution_report",
        }
        for entry in evaluations:
            validate_evaluation_id(entry.id)
            validate_evaluation_id(entry.step)
            if entry.id == "correction":
                raise ValueError("correction is a reserved preprocessing step")
            if artifact_keys.intersection(entry.output_keys):
                raise ValueError(f"Duplicate artifact keys for evaluation {entry.id}")
            artifact_keys.update(entry.output_keys)
            if entry.id == "index" or entry.id in entries or entry.step in steps:
                raise ValueError(f"Duplicate or reserved evaluation id/step: {entry.id}")
            if len(set(entry.output_keys)) != len(entry.output_keys):
                raise ValueError(f"Duplicate artifact keys for evaluation {entry.id}")
            for model_step in entry.routing_steps:
                validate_evaluation_id(model_step)
            if entry.failure_policy not in {"warning", "fail"}:
                raise ValueError(f"Invalid failure policy for {entry.id}")
            if entry.output_format not in {"json", "markdown"}:
                raise ValueError(f"Invalid output format for {entry.id}")
            entries[entry.id] = entry
            steps.add(entry.step)
        self._entries: Mapping[str, Evaluation] = MappingProxyType(entries)
        self.plan(tuple(entries))  # Validate even disabled definitions before processing audio.

    @property
    def entries(self) -> Mapping[str, Evaluation]:
        return self._entries

    def plan(self, selected: Sequence[str]) -> tuple[Evaluation, ...]:
        included: set[str] = set()

        def include(identifier: str) -> None:
            if identifier not in self.entries:
                raise ValueError(f"Unknown evaluation: {identifier}")
            if identifier in included:
                return
            included.add(identifier)
            for dependency in self.entries[identifier].depends_on:
                include(dependency)

        for identifier in selected:
            include(identifier)
        ordered: list[Evaluation] = []
        visited: set[str] = set()
        active: list[str] = []

        def visit(identifier: str) -> None:
            if identifier in active:
                raise ValueError(
                    f"Cyclic evaluation dependency: {' -> '.join([*active, identifier])}"
                )
            if identifier in visited:
                return
            active.append(identifier)
            entry = self.entries[identifier]
            for dependency in (*entry.depends_on, *entry.after):
                if dependency not in self.entries:
                    raise ValueError(f"Unknown dependency {dependency!r} of {identifier}")
                if dependency in included:
                    visit(dependency)
            active.pop()
            visited.add(identifier)
            ordered.append(entry)

        for identifier in self.entries:
            if identifier in included:
                visit(identifier)
        return tuple(ordered)

    def defaults(self, settings: RuntimeSettings) -> tuple[str, ...]:
        return tuple(entry.id for entry in self.entries.values() if entry.enabled(settings))


@dataclass(frozen=True)
class PromptEvaluation:
    id: str
    prompt: str
    depends_on: tuple[str, ...] = ()
    enabled: bool = True
    format: Literal["json", "markdown"] = "markdown"
    include_transcript: bool = True
    required_fields: tuple[str, ...] = ()
    model_step: str = ""
    failure_policy: Literal["warning", "fail"] = "warning"

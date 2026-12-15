"""Immutable input settings for one invocation, independent of process environment."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass(frozen=True)
class RuntimeSettings(Mapping[str, str]):
    inputs: Mapping[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "inputs", MappingProxyType(dict(self.inputs)))

    def __getitem__(self, name: str) -> str:
        return self.inputs[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.inputs)

    def __len__(self) -> int:
        return len(self.inputs)

    def copy(self) -> dict[str, str]:
        return dict(self.inputs)

    def with_values(self, values: Mapping[str, str]) -> RuntimeSettings:
        return RuntimeSettings({**self.inputs, **values})


DEFAULT_SETTINGS = RuntimeSettings()

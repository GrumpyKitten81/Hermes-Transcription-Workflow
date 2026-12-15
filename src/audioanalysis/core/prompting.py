"""Loaded prompt inputs shared by configuration and pure prompt composition."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping


@dataclass(frozen=True)
class PromptTemplate:
    config: Mapping[str, Any]
    example: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "config", MappingProxyType(dict(self.config)))

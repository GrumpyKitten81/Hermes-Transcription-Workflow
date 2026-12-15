"""Diagnostic events accepted by provider-independent report collectors."""

from typing import Any, Protocol


class DiagnosticSink(Protocol):
    def record_llm_call(
        self,
        *,
        operation: str,
        model: str,
        duration_s: float,
        prompt_chars: int,
        max_tokens: int,
        reasoning_effort: str | None,
        slot_id: str | None,
        finish_reason: str | None,
        usage: dict[str, Any] | None,
    ) -> None: ...

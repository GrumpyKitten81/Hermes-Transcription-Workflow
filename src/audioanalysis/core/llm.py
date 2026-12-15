"""Llm."""

from __future__ import annotations

from dataclasses import dataclass, field

from audioanalysis.core.diagnostics import diagnostic_url

VALID_REASONING_EFFORTS = frozenset({"none", "low", "medium", "high"})

DEFAULT_LOCAL_MODEL_TIMEOUT_SECONDS = 900

DEFAULT_LOCAL_MODEL_MIN_CONTEXT_LENGTH = 65536

DEFAULT_LOCAL_WORKER_PROBE_TIMEOUT_SECONDS = 180.0


class LocalModelError(RuntimeError):
    """Raised when the local model request fails or returns no content."""


@dataclass(frozen=True)
class LlmRequestDiagnostics:
    operation: str
    model: str
    base_url: str
    timeout_seconds: float
    max_tokens: int
    reasoning_effort: str | None
    system_chars: int
    user_chars: int
    extra: dict[str, str | int | float] = field(default_factory=dict)

    @property
    def total_chars(self) -> int:
        return self.system_chars + self.user_chars

    def format_error(self, exc: Exception) -> str:
        lines = [
            str(exc),
            "LLM request diagnostics:",
            f"  operation: {self.operation}",
            f"  model: {self.model}",
            f"  endpoint: {diagnostic_url(self.base_url)}/chat/completions",
            f"  timeout_seconds: {self.timeout_seconds}",
            f"  max_tokens: {self.max_tokens}",
            f"  reasoning_effort: {self.reasoning_effort or 'off'}",
            f"  system_prompt_chars: {self.system_chars}",
            f"  user_prompt_chars: {self.user_chars}",
            f"  total_prompt_chars: {self.total_chars}",
        ]
        for key in sorted(self.extra):
            lines.append(f"  {key}: {self.extra[key]}")
        return "\n".join(lines)


def is_local_model_timeout_error(exc: LocalModelError) -> bool:
    return "timed out" in str(exc).lower()

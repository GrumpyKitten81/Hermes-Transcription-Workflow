"""Json response."""

from __future__ import annotations

import json
import re
from typing import Any

from audioanalysis.core.models import LlmModelConfig
from audioanalysis.core.ports import DEFAULT_SERVICES, Services
from audioanalysis.core.requirements import RequirementsConfigError
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def parse_llm_json(
    response_text: str,
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> dict[str, Any]:
    return parse_llm_json_with_repair(
        response_text, allow_repair=False, settings=settings, services=services
    )


def parse_llm_json_with_repair(
    response_text: str,
    *,
    allow_repair: bool = True,
    model: LlmModelConfig | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> dict[str, Any]:
    text = _normalize_json_text(response_text)
    if not text:
        raise RequirementsConfigError("LLM returned empty JSON response.")

    last_error: RequirementsConfigError | None = None
    for candidate in _json_parse_candidates(text):
        try:
            return _decode_json_object(candidate)
        except RequirementsConfigError as exc:
            last_error = exc

    if not allow_repair or last_error is None:
        raise last_error or RequirementsConfigError("LLM returned empty JSON response.")

    repaired_text = repair_llm_json_text(
        text, last_error, model=model, settings=settings, services=services
    )
    for candidate in _json_parse_candidates(repaired_text):
        try:
            return _decode_json_object(candidate)
        except RequirementsConfigError as exc:
            last_error = exc

    raise last_error


def _normalize_json_text(response_text: str) -> str:
    text = response_text.strip().lstrip("\ufeff")
    if not text:
        return ""

    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    return text


def _json_parse_candidates(text: str) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()

    def add(candidate: str) -> None:
        normalized = candidate.strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            candidates.append(normalized)

    add(text)
    add(_remove_trailing_commas(text))

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        extracted = text[start : end + 1]
        add(extracted)
        add(_remove_trailing_commas(extracted))

    return candidates


def _remove_trailing_commas(text: str) -> str:
    return re.sub(r",\s*([}\]])", r"\1", text)


def _decode_json_object(text: str) -> dict[str, Any]:
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        preview = text[:500].replace("\n", "\\n")
        raise RequirementsConfigError(
            f"LLM returned invalid JSON: {exc}. Preview: {preview}"
        ) from exc

    if not isinstance(decoded, dict):
        raise RequirementsConfigError("LLM JSON response must be an object.")
    return decoded


def repair_llm_json_text(
    raw_text: str,
    error: Exception,
    *,
    model: LlmModelConfig | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> str:
    system_prompt = (
        "Du korrigierst defektes JSON. Antworte ausschließlich mit gültigem JSON — "
        "ohne Markdown, ohne Code-Fences, ohne Erklärung."
    )
    user_prompt = (
        f"Parse-Fehler: {error}\n\n"
        "Korrigiere das folgende JSON so, dass es gültig ist. "
        "Behalte die Struktur und Inhalte bei.\n\n"
        f"{raw_text.strip()}"
    )
    return services.text.complete_json(
        system_prompt,
        user_prompt,
        model=model,
        operation="repair_llm_json",
        settings=settings,
        diagnostics=services.diagnostics,
    )

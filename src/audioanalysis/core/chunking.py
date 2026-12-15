"""
Derive transcript chunk sizes from the configured LLM context length.
"""

from __future__ import annotations

from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings

DEFAULT_MIN_CHUNK_CHARS = 2000
DEFAULT_PROMPT_OVERHEAD_TOKENS = 8192
DEFAULT_CHARS_PER_TOKEN = 3.5
DEFAULT_INPUT_FRACTION = 0.20
DEFAULT_CORRECTION_OUTPUT_FRACTION = 0.08
DEFAULT_REQUIREMENTS_OUTPUT_FRACTION = 0.15
DEFAULT_ANALYSIS_OUTPUT_FRACTION = 0.06
DEFAULT_ANALYSIS_PROMPT_OVERHEAD_TOKENS = 6000
DEFAULT_LOCAL_MODEL_MAX_TOKENS = 30000
DEFAULT_REFERENCE_CONTEXT_LENGTH = 50176
DEFAULT_REFERENCE_MAX_TOKENS = 30000


def _setting_float(
    name: str, default: float, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> float:
    configured = settings.get(name, "").strip()
    if not configured:
        return default
    return float(configured)


def _setting_int(name: str, default: int, *, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    configured = settings.get(name, "").strip()
    if not configured:
        return default
    return int(configured)


def local_model_max_tokens(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    configured = settings.get("LOCAL_MODEL_MAX_TOKENS", "").strip().lower()
    if configured in {"", "auto"}:
        return DEFAULT_LOCAL_MODEL_MAX_TOKENS
    return max(512, int(configured))


def derive_max_tokens(
    context_length: int,
    *,
    reference_context_length: int = DEFAULT_REFERENCE_CONTEXT_LENGTH,
    reference_max_tokens: int = DEFAULT_REFERENCE_MAX_TOKENS,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> int:
    """Scale the output token budget proportionally to the loaded context length."""
    overhead = chunk_prompt_overhead_tokens(settings=settings)
    available = max(2048, context_length - overhead)
    reference_available = max(2048, reference_context_length - overhead)
    scaled = int(reference_max_tokens * available / reference_available)
    min_input_reserve = max(1024, int(available * chunk_input_fraction(settings=settings)))
    max_allowed = available - min_input_reserve
    return max(512, min(scaled, max_allowed))


def chunk_prompt_overhead_tokens(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    return max(
        512,
        _setting_int(
            "CHUNK_PROMPT_OVERHEAD_TOKENS", DEFAULT_PROMPT_OVERHEAD_TOKENS, settings=settings
        ),
    )


def chunk_chars_per_token(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float:
    return max(
        1.0, _setting_float("CHUNK_CHARS_PER_TOKEN", DEFAULT_CHARS_PER_TOKEN, settings=settings)
    )


def chunk_input_fraction(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float:
    return max(
        0.05,
        min(1.0, _setting_float("CHUNK_INPUT_FRACTION", DEFAULT_INPUT_FRACTION, settings=settings)),
    )


def correction_output_fraction(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float:
    return max(
        0.01,
        min(
            1.0,
            _setting_float(
                "CHUNK_CORRECTION_OUTPUT_FRACTION",
                DEFAULT_CORRECTION_OUTPUT_FRACTION,
                settings=settings,
            ),
        ),
    )


def requirements_output_fraction(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float:
    return max(
        0.01,
        min(
            1.0,
            _setting_float(
                "CHUNK_REQUIREMENTS_OUTPUT_FRACTION",
                DEFAULT_REQUIREMENTS_OUTPUT_FRACTION,
                settings=settings,
            ),
        ),
    )


def analysis_output_fraction(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> float:
    return max(
        0.01,
        min(
            1.0,
            _setting_float(
                "CHUNK_ANALYSIS_OUTPUT_FRACTION",
                DEFAULT_ANALYSIS_OUTPUT_FRACTION,
                settings=settings,
            ),
        ),
    )


def analysis_prompt_overhead_tokens(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> int:
    extra = _setting_int(
        "ANALYSIS_PROMPT_OVERHEAD_TOKENS",
        DEFAULT_ANALYSIS_PROMPT_OVERHEAD_TOKENS,
        settings=settings,
    )
    return chunk_prompt_overhead_tokens(settings=settings) + max(0, extra)


def usable_input_tokens(
    context_length: int, max_tokens: int, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> int:
    overhead = chunk_prompt_overhead_tokens(settings=settings)
    return max(1024, context_length - max_tokens - overhead)


def _context_cap_chars(
    context_length: int, max_tokens: int, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> int:
    chars_per_token = chunk_chars_per_token(settings=settings)
    input_fraction = chunk_input_fraction(settings=settings)
    return int(
        usable_input_tokens(context_length, max_tokens, settings=settings)
        * chars_per_token
        * input_fraction
    )


def _output_cap_chars(
    max_tokens: int, output_fraction: float, *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> int:
    return int(max_tokens * chunk_chars_per_token(settings=settings) * output_fraction)


def _clamp_chunk_chars(value: int) -> int:
    return max(DEFAULT_MIN_CHUNK_CHARS, value)


def correction_chunk_caps(
    context_length: int,
    max_tokens: int,
    *,
    output_fraction: float | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> tuple[int, int]:
    context_cap = _context_cap_chars(context_length, max_tokens, settings=settings)
    fraction = (
        output_fraction
        if output_fraction is not None
        else correction_output_fraction(settings=settings)
    )
    output_cap = _output_cap_chars(max_tokens, fraction, settings=settings)
    return context_cap, output_cap


def correction_chunk_limiting_factor(
    context_length: int,
    max_tokens: int,
    *,
    output_fraction: float | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> str:
    context_cap, output_cap = correction_chunk_caps(
        context_length, max_tokens, output_fraction=output_fraction, settings=settings
    )
    return "context_cap" if context_cap <= output_cap else "output_cap"


def derive_correction_chunk_chars(
    context_length: int,
    max_tokens: int | None = None,
    *,
    output_fraction: float | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> int:
    resolved_max_tokens = (
        max_tokens if max_tokens is not None else local_model_max_tokens(settings=settings)
    )
    context_cap = _context_cap_chars(context_length, resolved_max_tokens, settings=settings)
    fraction = (
        output_fraction
        if output_fraction is not None
        else correction_output_fraction(settings=settings)
    )
    output_cap = _output_cap_chars(resolved_max_tokens, fraction, settings=settings)
    return _clamp_chunk_chars(min(context_cap, output_cap))


def derive_requirements_chunk_chars(
    context_length: int,
    max_tokens: int | None = None,
    *,
    output_fraction: float | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> int:
    resolved_max_tokens = (
        max_tokens if max_tokens is not None else local_model_max_tokens(settings=settings)
    )
    context_cap = _context_cap_chars(context_length, resolved_max_tokens, settings=settings)
    fraction = (
        output_fraction
        if output_fraction is not None
        else requirements_output_fraction(settings=settings)
    )
    output_cap = _output_cap_chars(resolved_max_tokens, fraction, settings=settings)
    return _clamp_chunk_chars(min(context_cap, output_cap))


def derive_analysis_chunk_chars(
    context_length: int,
    max_tokens: int | None = None,
    *,
    output_fraction: float | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> int:
    resolved_max_tokens = (
        max_tokens if max_tokens is not None else local_model_max_tokens(settings=settings)
    )
    overhead = analysis_prompt_overhead_tokens(settings=settings)
    usable = max(1024, context_length - resolved_max_tokens - overhead)
    context_cap = int(
        usable * chunk_chars_per_token(settings=settings) * chunk_input_fraction(settings=settings)
    )
    fraction = (
        output_fraction
        if output_fraction is not None
        else analysis_output_fraction(settings=settings)
    )
    output_cap = _output_cap_chars(resolved_max_tokens, fraction, settings=settings)
    return _clamp_chunk_chars(min(context_cap, output_cap))


def configured_or_derived_chunk_chars(
    env_name: str,
    *,
    derive,
    context_length: int,
    max_tokens: int | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
) -> int:
    configured = settings.get(env_name, "").strip().lower()
    if configured in {"", "auto"}:
        return derive(context_length, max_tokens, settings=settings)
    value = int(configured)
    if value <= 0:
        return 0
    return max(1000, value)

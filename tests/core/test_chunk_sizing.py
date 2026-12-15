from audioanalysis.config.environment import capture_settings
from audioanalysis.core.chunking import (
    DEFAULT_MIN_CHUNK_CHARS,
    configured_or_derived_chunk_chars,
    correction_chunk_limiting_factor,
    derive_analysis_chunk_chars,
    derive_correction_chunk_chars,
    derive_max_tokens,
    derive_requirements_chunk_chars,
)


def test_derive_correction_chunk_chars_for_50176_context():
    # usable = 50176 - 30000 - 8192 = 11984
    # context_cap = 11984 * 3.5 * 0.20 = 8388
    # output_cap = 30000 * 3.5 * 0.08 = 8400
    assert derive_correction_chunk_chars(50176, 30000, settings=capture_settings()) == 8388


def test_derive_requirements_chunk_chars_for_50176_context():
    # context_cap = 8388
    # output_cap = 30000 * 3.5 * 0.15 = 15750
    assert derive_requirements_chunk_chars(50176, 30000, settings=capture_settings()) == 8388


def test_derive_correction_chunk_chars_scales_with_larger_context():
    larger = derive_correction_chunk_chars(131072, 60000, settings=capture_settings())
    smaller = derive_correction_chunk_chars(50176, 30000, settings=capture_settings())
    assert larger > smaller


def test_derive_correction_chunk_chars_respects_minimum():
    tiny = derive_correction_chunk_chars(8192, 4096, settings=capture_settings())
    assert tiny == DEFAULT_MIN_CHUNK_CHARS


def test_configured_or_derived_chunk_chars_uses_auto(monkeypatch):
    monkeypatch.delenv("TRANSCRIPT_CORRECTION_CHUNK_CHARS", raising=False)
    assert (
        configured_or_derived_chunk_chars(
            "TRANSCRIPT_CORRECTION_CHUNK_CHARS",
            derive=derive_correction_chunk_chars,
            context_length=50176,
            max_tokens=30000,
            settings=capture_settings(),
        )
        == 8388
    )


def test_configured_or_derived_chunk_chars_honors_explicit_value(monkeypatch):
    monkeypatch.setenv("TRANSCRIPT_CORRECTION_CHUNK_CHARS", "6000")
    assert (
        configured_or_derived_chunk_chars(
            "TRANSCRIPT_CORRECTION_CHUNK_CHARS",
            derive=derive_correction_chunk_chars,
            context_length=50176,
            max_tokens=30000,
            settings=capture_settings(),
        )
        == 6000
    )


def test_derive_analysis_chunk_chars_for_50176_context():
    # overhead = 8192 + 6000 = 14192
    # usable = 50176 - 30000 - 14192 = 5984
    # context_cap = 5984 * 3.5 * 0.20 = 4188
    # output_cap = 30000 * 3.5 * 0.06 = 6300
    assert derive_analysis_chunk_chars(50176, 30000, settings=capture_settings()) == 4188


def test_derive_analysis_chunk_chars_is_smaller_than_correction_for_same_context():
    correction = derive_correction_chunk_chars(50176, 30000, settings=capture_settings())
    analysis = derive_analysis_chunk_chars(50176, 30000, settings=capture_settings())
    assert analysis < correction


def test_configured_or_derived_chunk_chars_auto_keyword(monkeypatch):
    monkeypatch.setenv("TRANSCRIPT_CORRECTION_CHUNK_CHARS", "auto")
    assert (
        configured_or_derived_chunk_chars(
            "TRANSCRIPT_CORRECTION_CHUNK_CHARS",
            derive=derive_correction_chunk_chars,
            context_length=50176,
            max_tokens=30000,
            settings=capture_settings(),
        )
        == 8388
    )


def test_derive_max_tokens_matches_reference_point():
    assert derive_max_tokens(50176, settings=capture_settings()) == 30000


def test_derive_max_tokens_scales_with_larger_context():
    larger = derive_max_tokens(100096, settings=capture_settings())
    smaller = derive_max_tokens(25088, settings=capture_settings())
    assert larger > derive_max_tokens(50176, settings=capture_settings()) > smaller


def test_derive_correction_chunk_chars_scales_with_derived_max_tokens():
    larger = derive_correction_chunk_chars(
        100096, derive_max_tokens(100096, settings=capture_settings()), settings=capture_settings()
    )
    smaller = derive_correction_chunk_chars(
        50176, derive_max_tokens(50176, settings=capture_settings()), settings=capture_settings()
    )
    assert larger > smaller


def test_correction_chunk_limiting_factor_at_reference_point():
    assert (
        correction_chunk_limiting_factor(50176, 30000, settings=capture_settings()) == "context_cap"
    )
